// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "DisplayManager.h"
#include <log/log.h>

namespace android {

<<<<<<< HEAD
void DisplayManager::applySettings(const DisplayConfig& config) {
    bool do_smoothing = config.smooth_transition;
    // [OEM Feature]: Prevent smoothing at very low brightness to avoid flickering.
    if (do_smoothing && config.level < 10) {
        ALOGW("Smoothing disabled at low brightness.");
        do_smoothing = false;
    }
    mHardware->apply(config.level, do_smoothing);
}
||||||| BASE
void DisplayManager::applySettings(const DisplayConfig& config) {
    mHardware->apply(config.level);
}
=======
void DisplayManager::applySettings(const DisplayConfig& config) {
    mHardware->apply(config.brightness_level, config.enable_smoothing);
}
>>>>>>> upstream_refactor

} // namespace android