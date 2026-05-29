import os
import sys
import static_ffmpeg
static_ffmpeg.add_paths()
import torch
import uuid
import dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, CommandHandler, MessageHandler, filters

# Add melotts_repo to path
script_dir = os.path.dirname(os.path.abspath(__file__))
melotts_path = os.path.join(script_dir, 'melotts_repo')
sys.path.insert(0, melotts_path)

if not os.path.exists(os.path.join(melotts_path, 'melo')):
    print(f"ERROR: 'melo' folder not found in {melotts_path}")
    print("Please ensure you have cloned the repository correctly or downloaded the melotts_repo folder.")
    sys.exit(1)

try:
    from openvoice import se_extractor
    from openvoice.api import ToneColorConverter
except ImportError as e:
    print(f"ERROR: Could not import openvoice. Make sure you are running the script from the root folder. Details: {e}")
    sys.exit(1)

try:
    from melo.api import TTS
except ImportError as e:
    print(f"ERROR: Could not import melo. Details: {e}")
    print(f"Current sys.path: {sys.path}")
    sys.exit(1)

dotenv.load_dotenv()

# Initialization
ckpt_converter = 'checkpoints_v2/converter'
device = "cuda:0" if torch.cuda.is_available() else "cpu"
output_dir = 'outputs_v2'
os.makedirs(output_dir, exist_ok=True)

print(f"Initializing ToneColorConverter on {device}...")
tone_color_converter = ToneColorConverter(f'{ckpt_converter}/config.json', device=device)
tone_color_converter.load_ckpt(f'{ckpt_converter}/checkpoint.pth')

# Default target speaker embedding
print("Loading default speaker embedding...")
default_reference_speaker = 'resources/example_reference.mp3'
default_target_se, _ = se_extractor.get_se(default_reference_speaker, tone_color_converter, vad=False)

user_config = {} # Store user-specific target_se
tts_models = {} # Cache for TTS models

def get_tts_model(language):
    if language not in tts_models:
        print(f"Loading TTS model for {language}...")
        tts_models[language] = TTS(language=language, device=device)
    return tts_models[language]

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hi! I'm an OpenVoice V2 bot. 🎙️\n\n"
        "1️⃣ Send me a **voice message** or **audio file** to clone your voice.\n"
        "2️⃣ Send me any **text** and I'll read it in the cloned voice!\n\n"
        "Default voice is used until you provide your own."
    )

async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    attachment = update.message.voice or update.message.audio
    if not attachment:
        return

    await update.message.reply_text("📥 Receiving your voice...")
    file = await attachment.get_file()
    file_ext = "wav" # default to wav for processing
    file_path = f"{output_dir}/ref_{user_id}_{uuid.uuid4()}.{file_ext}"
    await file.download_to_file(file_path)

    await update.message.reply_text("⚙️ Cloning your voice... (this may take a moment)")
    try:
        new_target_se, _ = se_extractor.get_se(file_path, tone_color_converter, vad=False)
        user_config[user_id] = new_target_se
        await update.message.reply_text("✅ Voice cloned successfully! Now send me some text to speak.")
    except Exception as e:
        await update.message.reply_text(f"❌ Error cloning voice: {str(e)}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = update.message.text
    if not text:
        return

    current_target_se = user_config.get(user_id, default_target_se)

    await update.message.reply_text("🔊 Generating audio...")

    try:
        # Default to English (American)
        language = 'EN'
        model = get_tts_model(language)
        speaker_ids = model.hps.data.spk2id

        # Use 'EN-Default' or similar
        speaker_key = 'EN-Default'
        if speaker_key not in speaker_ids:
            speaker_key = list(speaker_ids.keys())[0]

        speaker_id = speaker_ids[speaker_key]
        speaker_key_norm = speaker_key.lower().replace('_', '-')

        source_se_path = f'checkpoints_v2/base_speakers/ses/{speaker_key_norm}.pth'
        if not os.path.exists(source_se_path):
            # Fallback to any available .pth in ses folder
            import glob
            fallback_ses = glob.glob('checkpoints_v2/base_speakers/ses/*.pth')
            if fallback_ses:
                source_se_path = fallback_ses[0]
            else:
                raise FileNotFoundError("Could not find base speaker embeddings in checkpoints_v2/base_speakers/ses/")

        source_se = torch.load(source_se_path, map_location=device)

        src_path = f'{output_dir}/tmp_{user_id}.wav'
        save_path = f'{output_dir}/output_{user_id}_{uuid.uuid4()}.wav'

        model.tts_to_file(text, speaker_id, src_path, speed=1.0)

        tone_color_converter.convert(
            audio_src_path=src_path,
            src_se=source_se,
            tgt_se=current_target_se,
            output_path=save_path,
            message="@MyShell")

        with open(save_path, 'rb') as audio:
            await update.message.reply_voice(voice=audio)

        if os.path.exists(src_path):
            os.remove(src_path)
        if os.path.exists(save_path):
            os.remove(save_path)
    except Exception as e:
        import traceback
        traceback.print_exc()
        await update.message.reply_text(f"❌ Error generating audio: {str(e)}")

if __name__ == '__main__':
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        print("Please set TELEGRAM_BOT_TOKEN in .env file")
        sys.exit(1)

    print("Bot is starting...")
    application = ApplicationBuilder().token(token).build()

    application.add_handler(CommandHandler('start', start))
    application.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_text))
    application.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_audio))

    application.run_polling()
