package gowhisper

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// fakeCLIEnv makes the test binary act as a fake whisper-cli when re-executed
// by CLITranscriber, so the subprocess paths run without whisper.cpp.
const fakeCLIEnv = "GOWHISPER_FAKE_CLI"

func TestMain(m *testing.M) {
	if mode := os.Getenv(fakeCLIEnv); mode != "" {
		os.Exit(runFakeCLI(mode, os.Args[1:]))
	}
	os.Exit(m.Run())
}

// runFakeCLI writes a partial transcript to <-of>.txt, then either fails
// ("fail") or blocks until killed ("hang").
func runFakeCLI(mode string, args []string) int {
	i := slices.Index(args, "-of")
	if i < 0 || i+1 >= len(args) {
		return 2
	}
	if err := os.WriteFile(args[i+1]+".txt", []byte("partial"), 0o644); err != nil {
		return 3
	}
	switch mode {
	case "fail":
		os.Stderr.WriteString("fake failure")
		return 1
	case "hang":
		time.Sleep(time.Minute)
		return 0
	}
	return 4
}

// newFakeCLITranscriber returns a transcriber that runs the fake CLI in mode,
// and the transcript path it will write for a WAV in a temp dir.
func newFakeCLITranscriber(t *testing.T, mode string) (tr *CLITranscriber, wav, txt string) {
	t.Helper()
	t.Setenv(fakeCLIEnv, mode)
	tr = NewCLITranscriber("model.bin")
	tr.Binary = os.Args[0]
	wav = filepath.Join(t.TempDir(), "a.wav")
	return tr, wav, wav + ".out.txt"
}

func TestNormalizeTranscript(t *testing.T) {
	cases := map[string]string{
		"  hello   world \n": "hello world",
		"line one\nline two": "line one line two",
		"":                   "",
		"   ":                "",
	}
	for in, want := range cases {
		if got := normalizeTranscript(in); got != want {
			t.Errorf("normalizeTranscript(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestCLITranscriberArgs(t *testing.T) {
	tr := NewCLITranscriber("/models/base.bin")
	tr.Language = "es"
	tr.Threads = 4
	got := tr.args("/tmp/a.wav", "/tmp/a.wav.out")
	want := []string{
		"-m", "/models/base.bin", "-f", "/tmp/a.wav",
		"-nt", "-otxt", "-of", "/tmp/a.wav.out", "-l", "es", "-t", "4",
	}
	if !slices.Equal(got, want) {
		t.Errorf("args = %v, want %v", got, want)
	}
}

func TestCLITranscriberRequiresModel(t *testing.T) {
	tr := &CLITranscriber{}
	if _, err := tr.Transcribe(context.Background(), "/tmp/a.wav"); err == nil {
		t.Fatal("expected an error when no model is set")
	}
}

func TestCLITranscriberCancelledContext(t *testing.T) {
	tr := NewCLITranscriber("model.bin")
	tr.Binary = filepath.Join(t.TempDir(), "missing-whisper-cli")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	if _, err := tr.Transcribe(ctx, "missing.wav"); !errors.Is(err, context.Canceled) {
		t.Fatalf("Transcribe error = %v, want context.Canceled", err)
	}
}

func TestCLITranscriberCancelledWhileRunning(t *testing.T) {
	tr, wav, txt := newFakeCLITranscriber(t, "hang")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	errc := make(chan error, 1)
	go func() {
		_, err := tr.Transcribe(ctx, wav)
		errc <- err
	}()

	// Cancel once the fake CLI is running, signalled by its partial output.
	deadline := time.Now().Add(30 * time.Second)
	for {
		if _, err := os.Stat(txt); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("fake whisper-cli never started")
		}
		time.Sleep(10 * time.Millisecond)
	}
	cancel()

	select {
	case err := <-errc:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Transcribe error = %v, want context.Canceled", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("Transcribe did not return after cancel")
	}
	if _, err := os.Stat(txt); !os.IsNotExist(err) {
		t.Errorf("partial transcript %s left behind (stat err = %v)", txt, err)
	}
}

func TestCLITranscriberFailureCleansUp(t *testing.T) {
	tr, wav, txt := newFakeCLITranscriber(t, "fail")

	_, err := tr.Transcribe(context.Background(), wav)
	if err == nil || !strings.Contains(err.Error(), "fake failure") {
		t.Fatalf("Transcribe error = %v, want whisper-cli failure with stderr", err)
	}
	if _, err := os.Stat(txt); !os.IsNotExist(err) {
		t.Errorf("partial transcript %s left behind (stat err = %v)", txt, err)
	}
}

func TestFFmpegRecorderArgs(t *testing.T) {
	r := NewFFmpegRecorder()
	got := r.args("/tmp/out.wav")
	want := []string{
		"-hide_banner", "-loglevel", "error",
		"-f", "avfoundation", "-i", ":0",
		"-ac", "1", "-ar", "16000", "-y", "/tmp/out.wav",
	}
	if !slices.Equal(got, want) {
		t.Errorf("args = %v, want %v", got, want)
	}
}

func TestFFmpegRecorderZeroValueDefaults(t *testing.T) {
	r := &FFmpegRecorder{}
	if r.binary() != "ffmpeg" || r.device() != ":0" || r.sampleRate() != 16000 || r.maxSeconds() != 60 {
		t.Errorf("zero-value defaults wrong: %q %q %d %d", r.binary(), r.device(), r.sampleRate(), r.maxSeconds())
	}
}
