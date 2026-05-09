# Preventing the Agent From Hearing Itself

When the agent speaks through speakers while the microphone stays hot, the automatic speech recognizer (ASR) can ingest the agent's own voice. The result is spurious transcriptions, premature turn-taking, or the agent interrupting itself. Below are practical strategies to keep playback out of the capture path. Mix and match according to the deployment environment.

## Hardware / Device-Level Mitigations
- **Full-duplex headsets:** Route audio through closed-back headsets or in-ear monitors so the microphone does not pick up speaker output.
- **Directional microphones:** Use cardioid or beamforming mics aimed at the human speaker, reducing off-axis pickup from the agent's speaker.
- **Physical separation:** Increase the distance or add acoustic baffling between speakers and microphone to attenuate the feedback loop.

## System Audio Routing
- **Virtual audio cables / loopback control:** Keep the agent's TTS output in the digital domain (e.g., VB-CABLE, Loopback, JACK). Feed the human a virtual device while ASR listens to a mic-only input.
- **Hardware mixer gating:** Route mic input through a mixer that can duck or mute channels automatically when the agent talks.

## Software Signal Processing
- **Acoustic Echo Cancellation (AEC):** Apply an AEC module (SpeexDSP, WebRTC AEC3, RNNoise-based stacks) with the agent's playback stream as the reference to subtract echoes before ASR.
- **Adaptive noise suppression:** Layer additional suppression tuned for steady-state playback noise to catch residual bleed-through.
- **Voice activity detection (VAD) gating:** Only forward mic audio to ASR when external VAD indicates a non-agent speaker is active.

## Conversational Protocols
- **Half-duplex turn taking:** Explicitly mute the microphone (software flag or hardware relay) while the agent is speaking, then re-enable once TTS playback stops.
- **Playback markers:** Inject markers into the ASR pipeline (e.g., `agent_speaking=True`) so transcripts produced during agent speech can be ignored.
- **Buffered ASR start:** After each agent response, delay ASR reactivation for a fixed cooldown window or until room noise drops below a threshold.

## Runtime Monitoring & Testing
- **Feedback detectors:** Monitor transcripts for verbatim matches to the agent's TTS output and flag repeated leaks for investigation.
- **End-to-end regression harness:** Record multi-turn sessions with loopback checks to ensure changes in TTS voice, volume, or environment do not reintroduce self-hearing.

Combining hardware isolation with software-level echo cancellation and deliberate conversational gating yields the most reliable, interruption-free experience.
