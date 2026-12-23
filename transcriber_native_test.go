//go:build whisper_cgo

package gowhisper

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func nativeTestModel(t *testing.T) string {
	t.Helper()
	model := filepath.Join(os.Getenv("HOME"), ".whatui", "ggml-base.bin")
	if _, err := os.Stat(model); err != nil {
		t.Skip("model not found at ~/.whatui/ggml-base.bin")
	}
	return model
}

func TestNativeTranscriberCancelledContext(t *testing.T) {
	tr := &NativeTranscriber{}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	wav := filepath.Join(t.TempDir(), "missing.wav")
	if _, err := tr.Transcribe(ctx, wav); !errors.Is(err, context.Canceled) {
		t.Fatalf("Transcribe error = %v, want context.Canceled", err)
	}
}

func TestNativeTranscriberCancelledContextWithModel(t *testing.T) {
	tr, err := NewNativeTranscriber(nativeTestModel(t))
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := tr.Transcribe(ctx, "missing.wav"); !errors.Is(err, context.Canceled) {
		t.Fatalf("Transcribe error = %v, want context.Canceled", err)
	}
}

// TestNativeTranscriberIntegration exercises the real CGO path end-to-end: it
// synthesizes speech with macOS `say`, then transcribes it. Skipped when the
// model or `say` is unavailable.
func TestNativeTranscriberIntegration(t *testing.T) {
	model := nativeTestModel(t)

	wav := filepath.Join(t.TempDir(), "speech.wav")
	if err := exec.Command("say", "-o", wav, "--data-format=LEI16@16000", "the quick brown fox").Run(); err != nil {
		t.Skipf("say unavailable: %v", err)
	}

	tr, err := NewNativeTranscriber(model)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	tr.Language = "en"

	text, err := tr.Transcribe(context.Background(), wav)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("transcript: %q", text)
	if !strings.Contains(strings.ToLower(text), "fox") {
		t.Errorf("expected transcript to contain 'fox', got %q", text)
	}
}
