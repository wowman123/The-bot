import os
import sys
import static_ffmpeg
static_ffmpeg.add_paths()
import torch
import glob

# Add melotts_repo to path
script_dir = os.path.dirname(os.path.abspath(__file__))
melotts_path = os.path.join(script_dir, 'melotts_repo')
sys.path.insert(0, melotts_path)

if not os.path.exists(os.path.join(melotts_path, 'melo')):
    print(f"ERROR: 'melo' folder not found in {melotts_path}")
    sys.exit(1)

from openvoice import se_extractor
from openvoice.api import ToneColorConverter
from melo.api import TTS

def test_pipeline():
    ckpt_converter = 'checkpoints_v2/converter'
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    output_dir = 'test_outputs'
    os.makedirs(output_dir, exist_ok=True)

    print(f"Initializing ToneColorConverter on {device}...")
    tone_color_converter = ToneColorConverter(f'{ckpt_converter}/config.json', device=device)
    tone_color_converter.load_ckpt(f'{ckpt_converter}/checkpoint.pth')

    print("Obtaining target speaker embedding...")
    reference_speaker = 'resources/example_reference.mp3'
    target_se, _ = se_extractor.get_se(reference_speaker, tone_color_converter, vad=False)

    print("Loading TTS model...")
    language = 'EN'
    model = TTS(language=language, device=device)
    speaker_ids = model.hps.data.spk2id

    speaker_key = 'EN-Default'
    if speaker_key not in speaker_ids:
        speaker_key = list(speaker_ids.keys())[0]

    speaker_id = speaker_ids[speaker_key]
    speaker_key_norm = speaker_key.lower().replace('_', '-')

    source_se_path = f'checkpoints_v2/base_speakers/ses/{speaker_key_norm}.pth'
    source_se = torch.load(source_se_path, map_location=device)

    text = "This is a test of the OpenVoice V2 pipeline."
    src_path = f'{output_dir}/tmp.wav'
    save_path = f'{output_dir}/output.wav'

    print("Generating base speech...")
    model.tts_to_file(text, speaker_id, src_path, speed=1.0)

    print("Converting tone color...")
    tone_color_converter.convert(
        audio_src_path=src_path,
        src_se=source_se,
        tgt_se=target_se,
        output_path=save_path,
        message="@MyShell")

    if os.path.exists(save_path):
        print(f"SUCCESS: Output file generated at {save_path}")
        return True
    else:
        print("FAILURE: Output file not generated")
        return False

if __name__ == '__main__':
    try:
        success = test_pipeline()
        sys.exit(0 if success else 1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
