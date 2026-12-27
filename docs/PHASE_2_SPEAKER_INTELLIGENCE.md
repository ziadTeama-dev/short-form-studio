# Speaker Intelligence — audio/visual speaker alignment

Status: optional implementation path. It must be validated on real creator media before becoming a default.

## What it adds

- Local speaker diarization with pyannote Community-1.
- A cached anonymous speaker timeline (SPEAKER_00, SPEAKER_01, and so on).
- Conservative audio/video association inside each shot: existing face tracking supplies stable face-track IDs, lower-face motion is sampled at the speaker timestamps, and a voice is linked to a face only when the synchronized evidence is strong and distinguishable.
- The active-speaker score is passed into the existing TargetTracker and HysteresisSelector. The existing predictive camera, composition checks, group handling, and FFmpeg renderer stay in place.
- Timeline edits are mapped into montage time before rendering.
- Missing packages, token, model access, audio, or inference failures fall back to the current visual-only framing path.

This does not identify real-world people. Speaker labels are anonymous and valid only within one source. The audio/video association in this first version is conservative mouth-motion correlation, not a dedicated learned active-speaker model such as Light-ASD. It deliberately leaves a speaker unmapped when evidence is weak (off-screen voice, tiny or occluded face, ambiguous two-shot, or low mouth motion). It makes no claim of reliable recognition of Egyptian Arabic or overlapping speakers; evaluate those cases using human-annotated media.

## Setup

1. Accept the access conditions for the pyannote Community-1 model on Hugging Face.
2. Create a Hugging Face access token with permission to read the gated model.
3. Install the optional dependency set:

    pip install -r requirements-speaker-intelligence.txt

4. Add the token to your local .env file. Never commit it:

    HF_TOKEN=hf_your_token_here
    SPEAKER_INTELLIGENCE_DEVICE=cpu

5. In Streamlit, enable Audio & extras → Local Speaker Intelligence. For CLI use, pass --speaker-intelligence.

Inference is local. Hugging Face is contacted to access/download the gated model; FFmpeg decodes a temporary mono 16 kHz WAV and the model runs locally. The WAV is deleted when inference finishes. The source-versioned cache stores only anonymous speaker timestamps, not audio or voice embeddings.

CPU is the default to avoid assuming CUDA compatibility or sufficient VRAM. Set SPEAKER_INTELLIGENCE_DEVICE=cuda only when the installed PyTorch build and GPU are compatible. The main requirements.txt does not install PyTorch or pyannote.

## Safety and fallback

- The checkbox/CLI switch is off by default. No audio is sent to a diarization cloud API.
- The token is read from HF_TOKEN or HUGGINGFACE_HUB_TOKEN; credentials are not included in pipeline options or saved-project metadata.
- Diarization failure does not fail clip rendering.
- Audio speakers are mapped independently per hard shot cut; face-track IDs are never carried across cuts.
- Visual evidence must pass minimum-motion and ambiguity-margin checks. Otherwise selection falls back to the existing framing score.
- This implementation influences AUTO reframing. Explicit manual framing modes retain their existing behavior.

## Verification scope

Pure tests cover interval normalization, overlap handling, timestamp boundaries, face/speaker association, ambiguity rejection, off-screen speakers, and mapping through non-chronological timeline edits. Real-world diarization accuracy, Arabic dialect performance, and editorial quality still require a human-annotated benchmark. No retention or virality claim is made.
