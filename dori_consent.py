# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Data transmission consent handling for Dori.

Before Dori sends any data to the Gemini API, the user must explicitly consent.
Once consent is given it is persisted locally so that the notice is not shown
again on subsequent runs. Consent can be revoked with `--revoke_consent`, and
can be given for a single run with `--accept_consent`.

Consent is only required when the configured model sends data to the Gemini
API. For other models, consent screen is not shown.
"""

import datetime
import json
import os
import pathlib
import sys

from absl import flags

import config as dori_config

# Bump this whenever the notice text changes materially so that users are
# asked to consent again.
CONSENT_VERSION = 1

_CONSENT_DIR_NAME = "dori"
_CONSENT_FILE_NAME = "consent.json"

_FLAGS_REVOKE_CONSENT = flags.DEFINE_bool(
    "revoke_consent",
    False,
    "Revoke previously given consent for sending data to the Gemini API and"
    " exit.",
)

_FLAGS_ACCEPT_CONSENT = flags.DEFINE_bool(
    "accept_consent",
    False,
    "Accept the data transmission notice without prompting for this run only,"
    " e.g. for non-interactive use. The consent is not persisted.",
)

CONSENT_NOTICE = """\
Dori: External LLM Data Transmission Notice (Gemini / Vertex AI)

You have configured Dori to use a Google Gemini API / Vertex AI backend. When using this backend, the following data from this machine will be sent DIRECTLY to the endpoint you configured:
• Code snippets relevant to your request
• Log excerpts, stack traces, and error messages
• File names or paths included in context

What Dori does NOT do:
• Dori has no servers of its own and collects no telemetry. Your API credentials and keys are stored in your local environment.  It does not store or forward your code, binaries, or logs to anyone other than the LLM endpoint you configured.
• Using Gemini is optional. To run completely offline or without Google services, configure a local or alternative LLM provider instead (see README).

Data Governance & Account Tier Notice:
• Data handling is governed by the terms of your chosen API provider account, not by Dori (licensed under Apache 2.0).
• Paid / Enterprise Gemini API & Vertex AI: Google does NOT use your prompts, code, or responses to train foundation models.
• Unpaid (Free-Tier) Gemini API: Submitted data MAY be reviewed by human reviewers and used to improve Google products and machine-learning models. Do NOT submit sensitive or proprietary source code using an unpaid-tier key.
- Gemini API Terms: https://ai.google.dev/gemini-api/terms
- Gemini API Data Logging: https://ai.google.dev/gemini-api/docs/logs-policy
- Vertex AI Data Governance: https://cloud.google.com/vertex-ai/generative-ai/docs/data-governance
• AI-generated fixes and analysis may contain errors. Always review and verify changes before committing or submitting.  Note:  All AI-generated patches and resolutions are provided as-is under the Apache 2.0 license, without warranties of any kind.
"""

CONSENT_PROMPT = "Proceed with sending context to your configured Gemini endpoint? [y/N]: "


def get_consent_path() -> pathlib.Path:
  """Returns the path of the file where consent is persisted."""
  config_home = os.environ.get("XDG_CONFIG_HOME")
  if config_home:
    base_dir = pathlib.Path(config_home)
  else:
    base_dir = pathlib.Path.home() / ".config"
  return base_dir / _CONSENT_DIR_NAME / _CONSENT_FILE_NAME


def has_consent(path: pathlib.Path | None = None) -> bool:
  """Returns True if the user has already consented to the current notice."""
  path = path or get_consent_path()
  try:
    with open(path, "r", encoding="utf-8") as f:
      data = json.load(f)
  except (OSError, ValueError):
    return False
  return (
      isinstance(data, dict)
      and data.get("consented") is True
      and data.get("version") == CONSENT_VERSION
  )


def save_consent(path: pathlib.Path | None = None) -> None:
  """Persists the user's consent."""
  path = path or get_consent_path()
  path.parent.mkdir(parents=True, exist_ok=True)
  data = {
      "consented": True,
      "version": CONSENT_VERSION,
      "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
  }
  tmp_path = path.with_name(path.name + ".tmp")
  with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
  os.replace(tmp_path, path)


def revoke_consent(path: pathlib.Path | None = None) -> bool:
  """Removes persisted consent.

  Args:
    path: Path of the consent file. Defaults to `get_consent_path()`.

  Returns:
    True if a stored consent was removed, False if there was nothing to revoke.
  """
  path = path or get_consent_path()
  try:
    path.unlink()
  except FileNotFoundError:
    return False
  return True


def ask_for_consent() -> bool:
  """Shows the data transmission notice and asks the user for consent.

  Returns:
    True if the user answered yes, False otherwise.
  """
  print(CONSENT_NOTICE)
  try:
    answer = input(CONSENT_PROMPT)
  except (EOFError, KeyboardInterrupt):
    print()
    return False
  return answer.strip().lower() in ("y", "yes")


def check_consent() -> None:
  """Handles data transmission consent.

  User is only asked for consent when the model configured via the command-line
  flags or `--config` file sends data to the Gemini API.
  """
  if _FLAGS_REVOKE_CONSENT.value and _FLAGS_ACCEPT_CONSENT.value:
    print("--revoke_consent and --accept_consent cannot be used together.")
    sys.exit(1)

  if _FLAGS_REVOKE_CONSENT.value:
    if revoke_consent():
      print(f"Consent revoked. Removed {get_consent_path()}.")
    else:
      print("No stored consent found. Nothing to revoke.")
    sys.exit(0)

  if "gemini" not in dori_config.load_from_flags().model_name.lower():
    return

  if has_consent():
    return

  if _FLAGS_ACCEPT_CONSENT.value:
    print(
        "Consent to sending data to the Gemini API was accepted for this run"
        " via --accept_consent.\n"
    )
    return

  if not ask_for_consent():
    print(
        "Consent was not given. Exiting (configure a local or non-Google LLM"
        " to run without Gemini)."
    )
    sys.exit(1)

  try:
    save_consent()
  except OSError as e:
    print(
        f"Warning: failed to save consent to {get_consent_path()}: {e}\n"
        "You will be asked again next time.\n"
    )
