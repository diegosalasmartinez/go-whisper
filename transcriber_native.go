//go:build whisper_cgo

package gowhisper

/*
#cgo CFLAGS: -I/opt/homebrew/include
#cgo LDFLAGS: -L/opt/homebrew/lib -lwhisper -lggml -lggml-base
#include <stdlib.h>
#include <whisper.h>
#include <ggml-backend.h>

static bool should_abort(void *data) {
    return __atomic_load_n((int *)data, __ATOMIC_RELAXED) != 0;
}

static void request_abort(int *flag) {
    __atomic_store_n(flag, 1, __ATOMIC_RELAXED);
}

static void install_abort_callback(struct whisper_full_params *params, int *flag) {
    params->abort_callback = should_abort;
    params->abort_callback_user_data = flag;
}
*/
import "C"

import (
	"context"
	"errors"
	"strings"
	"sync"
	"unsafe"
)

// NativeTranscriber transcribes in-process through CGO bindings to whisper.cpp.
// NewNativeTranscriber loads the model once for reuse across calls. Model
// loading is not cancellable. Transcribe checks for cancellation before work
// starts, and whisper.cpp checks again after each encoder pass and decoder
// step, so a cancel during inference can wait for a full encoder pass. A
// cancelled call returns ctx.Err().
// Build with the "whisper_cgo" tag and link against an installed whisper.cpp.
type NativeTranscriber struct {
	Language string

	mu  sync.Mutex
	ctx *C.struct_whisper_context
}

// NewNativeTranscriber loads the model at modelPath. Loading cannot be
// cancelled. Call Close to free the model.
func NewNativeTranscriber(modelPath string) (*NativeTranscriber, error) {
	// Register the available compute backends (CPU, Metal) before init; without
	// this the device registry is empty and model loading aborts.
	C.ggml_backend_load_all()

	cModel := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cModel))

	params := C.whisper_context_default_params()
	ctx := C.whisper_init_from_file_with_params(cModel, params)
	if ctx == nil {
		return nil, errors.New("gowhisper: failed to load whisper model")
	}
	return &NativeTranscriber{Language: "auto", ctx: ctx}, nil
}

// Close releases the model. The transcriber cannot be used afterward.
func (t *NativeTranscriber) Close() {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.ctx != nil {
		C.whisper_free(t.ctx)
		t.ctx = nil
	}
}

// Transcribe checks ctx before decoding the WAV, after acquiring the model
// lock and just before inference. During inference, whisper.cpp's abort
// callback is checked only between graph evaluations (after each encoder pass
// and each decoder step), so cancellation is not instantaneous: the worst case
// is one full encoder pass, which can take seconds on CPU. A cancelled call
// returns ctx.Err(). Later cancellation does not discard a completed transcript.
func (t *NativeTranscriber) Transcribe(ctx context.Context, wavPath string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	samples, err := decodeWAV(wavPath)
	if err != nil {
		return "", err
	}
	if len(samples) == 0 {
		return "", nil
	}

	t.mu.Lock()
	defer t.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if t.ctx == nil {
		return "", errors.New("gowhisper: transcriber is closed")
	}

	params := C.whisper_full_default_params(C.WHISPER_SAMPLING_GREEDY)
	params.print_progress = C.bool(false)
	params.print_realtime = C.bool(false)
	params.print_timestamps = C.bool(false)

	lang := t.Language
	if lang == "" {
		lang = "auto"
	}
	cLang := C.CString(lang)
	defer C.free(unsafe.Pointer(cLang))
	params.language = cLang

	if err := t.infer(ctx, params, samples); err != nil {
		return "", err
	}

	var b strings.Builder
	for i := 0; i < int(C.whisper_full_n_segments(t.ctx)); i++ {
		b.WriteString(C.GoString(C.whisper_full_get_segment_text(t.ctx, C.int(i))))
	}
	return normalizeTranscript(b.String()), nil
}

// infer runs with t.mu held.
func (t *NativeTranscriber) infer(ctx context.Context, params C.struct_whisper_full_params, samples []float32) error {
	flag := (*C.int)(C.calloc(1, C.sizeof_int))
	if flag == nil {
		return errors.New("gowhisper: failed to allocate abort flag")
	}
	C.install_abort_callback(&params, flag)

	done := make(chan struct{})
	stop := context.AfterFunc(ctx, func() {
		C.request_abort(flag)
		close(done)
	})
	defer func() {
		if !stop() {
			// The callback started. Wait for its store before freeing the flag.
			<-done
		}
		C.free(unsafe.Pointer(flag))
	}()

	if err := ctx.Err(); err != nil {
		return err
	}
	if C.whisper_full(t.ctx, params, (*C.float)(unsafe.Pointer(&samples[0])), C.int(len(samples))) != 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		return errors.New("gowhisper: whisper_full failed")
	}
	return nil
}
