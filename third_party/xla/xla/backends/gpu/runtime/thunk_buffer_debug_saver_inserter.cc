/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "xla/backends/gpu/runtime/custom_call_thunk.h"
#include "xla/backends/gpu/runtime/runtime_intrinsics.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/shaped_slice.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_buffer_debug_filter.h"
#include "xla/ffi/attribute_map.h"
#include "xla/ffi/ffi.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/runtime/buffer_use.h"
#include "xla/service/buffer_assignment.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {
std::unique_ptr<Thunk> RunDebugSaverInserterInternal(
    const HloModule* hlo_module, std::unique_ptr<Thunk> thunk,
    const std::string& path) {
  std::vector<std::unique_ptr<Thunk>> in;
  in.emplace_back(std::move(thunk));

  absl::flat_hash_set<BufferAllocation::Slice> processed;

  Thunk::BufferUses uses = in[0]->buffer_uses();

  // Results are last in the list. Process in reverse order in case of InOut
  // argument, which appears in the list twice.
  for (int i = uses.size() - 1; i >= 0; i--) {
    const BufferUse& buffer = uses[i];
    if (buffer.access() != BufferUse::MemoryAccess::kWrite) {
      continue;
    }

    const BufferAllocation::Slice& slice = buffer.slice();
    if (processed.contains(slice)) {
      continue;
    }
    processed.insert(slice);

    for (const auto& [hlo, offset_size] :
         slice.allocation()->assigned_buffers()) {
      if (offset_size.offset != slice.offset() ||
          offset_size.size != slice.size()) {
        continue;
      }
      if (hlo->instruction()->name() !=
          in[0]->thunk_info().profile_annotation) {
        continue;
      }
      if (hlo->shape().element_type() != slice.element_type()) {
        continue;
      }
      ShapedSlice output{slice, hlo->shape()};
      ffi::AttributesMap attributes{
          {"dir", ffi::Attribute{path}},
          {"metadata", {in[0]->thunk_info().profile_annotation}}};

      // FIXME(b/446095941): update after cr/831938371 submitted.
      auto log_thunk = *CustomCallThunk::Create(
          Thunk::ThunkInfo(), std::string{kXlaGpuAppendToFileCustomCallTag},
          {output}, {std::nullopt}, attributes, hlo_module->entry_computation(),
          "GPU");
      log_thunk->add_control_predecessor(in[0].get());
      in.emplace_back(std::move(log_thunk));

      break;
    }
  }

  auto wrapped_thunk =
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(), std::move(in));
  return std::unique_ptr<Thunk>(std::move(wrapped_thunk));
}

}  // namespace

absl::Status RunDebugSaverInserter(SequentialThunk* root_thunk,
                                   const DebugOptions& debug_options,
                                   const HloModule* absl_nonnull hlo_module) {
  ThunkFilter thunk_filter = CreateThunkFilter(debug_options);
  root_thunk->TransformAllNestedThunks([&](std::unique_ptr<Thunk> thunk) {
    if (thunk_filter(*thunk) == InstrumentAction::kSkip) {
      return thunk;
    }
    return RunDebugSaverInserterInternal(
        hlo_module, std::move(thunk),
        debug_options.xla_gpu_experimental_debug_buffer_saver_directory());
  });

  return absl::OkStatus();
}

}  // namespace xla::gpu
