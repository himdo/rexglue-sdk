/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <array>
#include <cstring>

#include <rex/assert.h>
#include <rex/audio/conversion.h>
#include <rex/audio/downmix.h>
#include <rex/audio/flags.h>
#include <rex/audio/sdl/sdl_audio_driver.h>
#include <rex/audio/stereo_boost.h>
#include <rex/cvar.h>
#include <rex/dbg.h>
#include <rex/logging.h>
#include <rex/perf/counter.h>
#include <SDL3/SDL.h>

REXCVAR_DEFINE_BOOL(audio_mute, false, "Audio", "Mute audio output");

REXCVAR_DEFINE_INT32(audio_stereo_boost_percent, 100, "Audio",
                     "Stereo output gain in percent with linked soft peak limiting")
    .range(100, 200)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

// Some endpoints report 5.1 or 7.1 but only play the front pair to the ears
// (a "7.1" USB headset with its virtual surround off, an HDMI TV's own
// speakers). Handing those the 5.1 mix loses centre and rear, so a voice
// behind the camera goes silent. "stereo" folds the mix to two channels on the
// host whatever the endpoint reports; "surround" keeps all six even on a
// stereo endpoint and leaves the downmix to SDL.
REXCVAR_DEFINE_STRING(audio_output_channels, "auto", "Audio",
                      "Output channels: auto (stereo fold on endpoints with 2 channels or "
                      "fewer, 5.1 otherwise), stereo (always fold to 2), surround (always 5.1)")
    .allowed({"auto", "stereo", "surround"})
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

namespace rex::audio::sdl {

SDLAudioDriver::SDLAudioDriver(memory::Memory* memory, rex::thread::Semaphore* semaphore)
    : AudioDriver(memory), semaphore_(semaphore) {}

SDLAudioDriver::~SDLAudioDriver() = default;

bool SDLAudioDriver::Initialize() {
  if (InitializeDevice()) return true;
  // Release only this driver's partial SDL resources. Do not switch the global
  // backend: other clients may still have working devices.
  Shutdown();
  silent_sink_ = std::make_unique<ClockedAudioSink>([this] {
    if (!semaphore_->Release(1, nullptr)) {
      REXAPU_WARN("Silent audio: unable to return consumed frame permit");
    }
  });
  if (!silent_sink_->Start()) {
    silent_sink_.reset();
    REXAPU_ERROR("Unable to start silent audio fallback worker");
    return false;
  }
  REXAPU_WARN("Audio device unavailable; using clocked silent output for this client");
  return true;
}

bool SDLAudioDriver::InitializeDevice() {
  // Set audio category for proper OS audio handling
  SDL_SetHint(SDL_HINT_AUDIO_CATEGORY, "playback");

  // Set app name for audio device identification
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_NAME_STRING, "rexglue");

  if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
    REXAPU_ERROR("SDL_InitSubSystem(SDL_INIT_AUDIO) failed: {}", SDL_GetError());
    return false;
  }
  sdl_initialized_ = true;

  SDL_AudioSpec desired_spec = {};
  SDL_AudioSpec obtained_spec = {};
  desired_spec.freq = frame_frequency_;
  desired_spec.format = SDL_AUDIO_F32LE;
  desired_spec.channels = frame_channels_;
  sdl_device_channels_ = frame_channels_;
  sdl_stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired_spec,
                                          SDLCallback, this);
  if (!sdl_stream_) {
    REXAPU_ERROR("SDL_OpenAudioDeviceStream() failed: {}", SDL_GetError());
    return false;
  }

  SDL_AudioDeviceID sdl_device = SDL_GetAudioStreamDevice(sdl_stream_);
  if (!sdl_device) {
    REXAPU_ERROR("SDL_GetAudioStreamDevice() failed: {}", SDL_GetError());
    return false;
  }

  if (!SDL_GetAudioDeviceFormat(sdl_device, &obtained_spec, NULL)) {
    REXAPU_WARN("SDL_GetAudioDeviceFormat() failed: {}", SDL_GetError());
    obtained_spec = desired_spec;
  }

  // A 1-channel device gets the stereo fold too, then SDL collapses to mono.
  // Handing it a 6ch stream instead would use SDL's own downmix.
  // On a wider endpoint SDL only copies 5.1 into its layout (5.1 to 7.1 leaves
  // the side pair silent and folds nothing to the front), so "stereo" is the
  // way to keep centre and rear on an endpoint that only plays the front pair.
  const std::string& output_channels = REXCVAR_GET(audio_output_channels);
  const bool fold_to_stereo = output_channels == "stereo" ||
                              (output_channels != "surround" && obtained_spec.channels <= 2);
  if (fold_to_stereo) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
    desired_spec.channels = 2;
    sdl_device_channels_ = 2;
    sdl_stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired_spec,
                                            SDLCallback, this);
    if (!sdl_stream_) {
      REXAPU_ERROR("SDL_OpenAudioDeviceStream() stereo fallback failed: {}", SDL_GetError());
      return false;
    }
    sdl_device = SDL_GetAudioStreamDevice(sdl_stream_);
    if (!sdl_device) {
      REXAPU_ERROR("SDL_GetAudioStreamDevice() failed after stereo fallback: {}", SDL_GetError());
      return false;
    }
  }

  // The endpoint layout decides which mix the callback runs, and it is the
  // first thing worth knowing when a report says the balance is wrong on one
  // speaker setup and right on another.
  const char* device_name = SDL_GetAudioDeviceName(sdl_device);
  REXAPU_INFO(
      "audio endpoint '{}': {} ch, {} Hz, format 0x{:04X}; submitting {} ch "
      "(audio_output_channels={})",
      device_name ? device_name : "?", obtained_spec.channels, obtained_spec.freq,
      static_cast<uint32_t>(obtained_spec.format), static_cast<int>(sdl_device_channels_),
      output_channels);

  if (fold_to_stereo) {
    stereo_boost_percent_ = std::clamp(REXCVAR_GET(audio_stereo_boost_percent), 100, 200);
    if (stereo_boost_percent_ > 100) {
      REXAPU_INFO("Stereo output gain: {}%", stereo_boost_percent_);
    }
  }
  if (!SDL_ResumeAudioDevice(sdl_device)) {
    REXAPU_ERROR("SDL_ResumeAudioDevice() failed: {}", SDL_GetError());
    return false;
  }

  return true;
}

void SDLAudioDriver::SubmitFrame(uint32_t frame_ptr) {
  if (silent_sink_) {
    if (!silent_sink_->Submit()) {
      REXAPU_WARN("Silent audio: frame queue is stopped or full");
    }
    return;
  }
  const auto input_frame = memory_->TranslateVirtual<float*>(frame_ptr);
  // The pipe holds every frame the semaphore can have outstanding, so it is
  // only full when the guest submits without waiting for a permit. Drop the
  // frame then rather than grow the queue (and the latency) without bound.
  if (!pipe_.Push(input_frame)) {
    static bool warned = false;
    if (!warned) {
      REXAPU_WARN("SDLAudioDriver::SubmitFrame: frame pipe full, dropping frames");
      warned = true;
    }
    return;
  }

  static uint32_t sdl_submit_count = 0;
  if (sdl_submit_count < 10) {
    REXAPU_DEBUG("SDLAudioDriver::SubmitFrame: frame_ptr={:08X} queued_count={}", frame_ptr,
                 pipe_.Depth());
    sdl_submit_count++;
  }
  PROFILE_BUFFER_QUEUE_DEPTH(static_cast<int64_t>(pipe_.Depth()));
}

void SDLAudioDriver::Shutdown() {
  // Join before the owning AudioSystem destroys this client's semaphore.
  if (silent_sink_) {
    silent_sink_->Stop();
    silent_sink_.reset();
  }
  if (sdl_stream_) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
  }
  if (sdl_initialized_) {
    SDL_QuitSubSystem(SDL_INIT_AUDIO);
    sdl_initialized_ = false;
  }
}

void SDLAudioDriver::SDLCallback(void* userdata, SDL_AudioStream* stream, int additional_amount,
                                 [[maybe_unused]] int total_amount) {
  SCOPE_profile_cpu_f("apu");
  if (!userdata || !stream) {
    REXAPU_ERROR("SDLAudioDriver::SDLCallback called with nullptr.");
    return;
  }
  const auto driver = static_cast<SDLAudioDriver*>(userdata);
  if (additional_amount <= 0) {
    return;
  }
  const int channels = driver->sdl_device_channels_;
  assert_true(channels == 2 || channels == 6);
  const int stride = static_cast<int>(sizeof(float)) * channels;
  const int len = stride * static_cast<int>(channel_samples_);
  // Room for a whole frame at the widest layout. Fixed, so the device thread
  // never allocates.
  alignas(32) float data[frame_samples_];
  // Snapshot once. A change mid-callback would split the frame across two mixes.
  const bool mute = REXCVAR_GET(audio_mute);
  TryReadOutputMix(driver->output_mix_, driver->mix_version_);
  const auto& fold = driver->output_mix_.stereo;
  const auto& mix = driver->output_mix_.surround;
  const float gain = driver->output_mix_.gain;
  while (additional_amount > 0) {
    int bytes = len;
    if (const float* buffer = driver->pipe_.Front()) {
      if (!mute) {
        if (channels == 2) {
          conversion::sequential_6_BE_to_interleaved_2_LE(data, buffer, channel_samples_, fold,
                                                          gain);
          BoostStereo(data, channel_samples_, driver->stereo_boost_percent_);
        } else {
          conversion::sequential_6_BE_to_interleaved_6_LE(data, buffer, channel_samples_, mix,
                                                          gain);
        }
      }
      driver->ramp_.Output(data, channel_samples_, channels, mute);
      driver->pipe_.Pop();
      // The frame is consumed: nothing reads the slot after Pop(). Return its
      // permit now, so the guest can mix the next frame while SDL queues this
      // one, and so a failed put below cannot leak the permit (which used to
      // silence the client for good once all of them had leaked).
      auto ret = driver->semaphore_->Release(1, nullptr);
      assert_true(ret);
    } else {
      // Underrun. Put only the silence SDL asked for, rounded up to whole
      // sample frames. A whole 256-sample frame of it would sit in the stream
      // ahead of the next real frame and delay it by up to 5 ms.
      const int samples = (std::min(len, additional_amount) + stride - 1) / stride;
      bytes = samples * stride;
      driver->ramp_.Missing(data, static_cast<unsigned>(samples), channels, mute);
    }
    if (!SDL_PutAudioStreamData(stream, data, bytes)) {
      REXAPU_ERROR("SDL_PutAudioStreamData() failed: {}", SDL_GetError());
      break;
    }
    additional_amount -= bytes;
  }
}

}  // namespace rex::audio::sdl
