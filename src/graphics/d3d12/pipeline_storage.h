/**
 * @file        src/graphics/d3d12/pipeline_storage.h
 * @brief       Scheduling for the Direct3D 12 shader and pipeline storage writer.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstring>
#include <deque>
#include <type_traits>
#include <utility>

namespace rex::graphics::d3d12::storage {

// The caller holds the storage queue mutex for both operations. A submission
// with no new records must leave earlier requests intact.
inline bool RequestFlush(bool& dirty, bool& requested) {
  if (!std::exchange(dirty, false)) {
    return false;
  }
  return !std::exchange(requested, true);
}

enum class Action { kProcess, kWait, kStop };

// The owning cache keeps shaders alive until it has joined the writer. Copy
// pipeline records byte-for-byte before releasing the queue lock: their stored
// hash covers the full object representation of the pipeline description.
template <typename Shader, typename Description>
struct WriteBatch {
  static_assert(std::is_trivially_copyable_v<Description>);

  const Shader* shader = nullptr;
  Description pipeline;
  bool write_pipeline = false;
  bool flush_shaders = false;
  bool flush_pipelines = false;

  Action Take(std::deque<const Shader*>& shaders, std::deque<Description>& pipelines,
              bool& shader_flush_pending, bool& pipeline_flush_pending, bool stopping) {
    shader = nullptr;
    write_pipeline = !pipelines.empty();
    flush_shaders = shaders.empty() && std::exchange(shader_flush_pending, false);
    flush_pipelines = !write_pipeline && std::exchange(pipeline_flush_pending, false);
    if (!shaders.empty()) {
      shader = shaders.front();
      shaders.pop_front();
    }
    if (write_pipeline) {
      std::memcpy(&pipeline, &pipelines.front(), sizeof(pipeline));
      pipelines.pop_front();
    }

    // A flush alone is work. Even on shutdown, finish both queues and their
    // pending flushes before the owner can close the files.
    if (shader || write_pipeline || flush_shaders || flush_pipelines) {
      return Action::kProcess;
    }
    return stopping ? Action::kStop : Action::kWait;
  }
};

}  // namespace rex::graphics::d3d12::storage
