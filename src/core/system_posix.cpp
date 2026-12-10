/**
 * @file        core/system_posix.cpp
 * @brief       POSIX implementations of rex/system.h platform helpers.
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License
 */

#include <cstdio>
#include <string>

#include <rex/system.h>

#ifdef __linux__
#include <SDL3/SDL.h>
#endif

namespace rex {

// Shows a native message box and blocks until it is closed (the contract in
// rex/system.h, which matches MessageBoxW on Windows).
//
// Linux uses SDL3's simple message box -- SDL is the SDK's windowing layer
// already, and SDL_ShowSimpleMessageBox initialises the video driver itself
// when it has not run yet, so the dialog works at the earliest startup hooks
// (before the game window exists). The stderr line below stays as the
// fallback: it records the message when no display can be reached (the box
// returns false) and it is the whole implementation on other POSIX
// platforms, which have no message box yet.
void ShowSimpleMessageBox(SimpleMessageBoxType type, std::string_view message) {
  const char* level = "INFO";
  switch (type) {
    case SimpleMessageBoxType::Help:
      level = "INFO";
      break;
    case SimpleMessageBoxType::Warning:
      level = "WARNING";
      break;
    case SimpleMessageBoxType::Error:
      level = "ERROR";
      break;
  }

#ifdef __linux__
  SDL_MessageBoxFlags flags = SDL_MESSAGEBOX_ERROR;
  switch (type) {
    case SimpleMessageBoxType::Help:
      flags = SDL_MESSAGEBOX_INFORMATION;
      break;
    case SimpleMessageBoxType::Warning:
      flags = SDL_MESSAGEBOX_WARNING;
      break;
    case SimpleMessageBoxType::Error:
      flags = SDL_MESSAGEBOX_ERROR;
      break;
  }
  const std::string text(message);
  // A null parent centres the dialog on its own; the callers at startup run
  // before (or without) a game window, and the modal loop owns the screen
  // until the user closes it, which is what the Windows path does too.
  if (SDL_ShowSimpleMessageBox(flags, "ReXGlue", text.c_str(), nullptr)) return;
  // No display (or SDL failed): fall through to the log line so the message
  // is not lost in a headless run.
#endif

  std::fprintf(stderr, "[%s] %.*s\n", level, static_cast<int>(message.size()), message.data());
  std::fflush(stderr);
}

}  // namespace rex