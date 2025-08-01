import asyncio
import json
import os
import uuid
from google import genai
import base64
from google.genai import types
import websockets  # Correct import
import io
from pydub import AudioSegment
import datetime

# Load API key directly
gemini_api_key = "AIzaSyB0OlP_G1JsBRcPqML0_cDMNcAKo7AB_4A"
MODEL = "gemini-2.0-flash-live-001"  # For multimodal

# Initialize client with API key
client = genai.Client(
    api_key=gemini_api_key,
    http_options={
        'api_version': 'v1alpha',
    }
)

# Global variable for session handle
previous_session_handle = None

# Load previous session handle from a file
def load_previous_session_handle():
    global previous_session_handle
    try:
        with open('session_handle.json', 'r') as f:
            data = json.load(f)
            print(f"Loaded previous session handle: {data.get('previous_session_handle', None)}")
            previous_session_handle = data.get('previous_session_handle', None)
            return previous_session_handle
    except FileNotFoundError:
        previous_session_handle = None
        return None

# Save previous session handle to a file
def save_previous_session_handle(handle):
    global previous_session_handle
    previous_session_handle = handle
    with open('session_handle.json', 'w') as f:
        json.dump({'previous_session_handle': handle}, f)

# Load initial session handle
load_previous_session_handle()

async def gemini_session_handler(websocket):
    global previous_session_handle
    print(f"Starting Gemini session")
    try:
        config_message = await websocket.recv()
        config_data = json.loads(config_message)

        # Clear any invalid session handle
        if previous_session_handle:
            try:
                # Test if the session handle is still valid
                test_config = types.LiveConnectConfig(
                    response_modalities=["AUDIO"],
                    session_resumption=types.SessionResumptionConfig(
                        handle=previous_session_handle
                    )
                )
                async with client.aio.live.connect(model=MODEL, config=test_config) as test_session:
                    pass
            except Exception as e:
                print(f"Previous session handle invalid: {e}")
                previous_session_handle = None
                save_previous_session_handle(None)

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
                ),
                language_code='en-US',
            ),
            system_instruction="You are a helpful assistant.",
            session_resumption=types.SessionResumptionConfig(
                handle=previous_session_handle
            ) if previous_session_handle else None,
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )

        async with client.aio.live.connect(model=MODEL, config=config) as session:
            try:
                async def send_to_gemini():
                    try:
                        async for message in websocket:
                            try:
                                data = json.loads(message)
                                
                                if "realtime_input" in data:
                                    for chunk in data["realtime_input"]["media_chunks"]:
                                        if chunk["mime_type"] == "audio/pcm":
                                            await session.send(input={
                                                "mime_type": "audio/pcm",
                                                "data": chunk["data"]
                                            })
                                        elif chunk["mime_type"].startswith("image/"):
                                            await session.send(input={
                                                "mime_type": chunk["mime_type"],
                                                "data": chunk["data"]
                                            })
                                
                                elif "text" in data:
                                    text_content = data["text"]
                                    await session.send(input={
                                        "mime_type": "text/plain",
                                        "data": text_content
                                    })
                            except Exception as e:
                                print(f"Error sending to Gemini: {e}")
                                await websocket.send(json.dumps({"error": str(e)}))
                    except Exception as e:
                        print(f"Error in send_to_gemini: {e}")
                    finally:
                        print("send_to_gemini closed")

                async def receive_from_gemini():
                    try:
                        while True:
                            print("receiving from gemini")
                            async for response in session.receive():
                                if response.server_content and hasattr(response.server_content, 'interrupted') and response.server_content.interrupted is not None:
                                    print(f"[{datetime.datetime.now()}] Generation interrupted")
                                    await websocket.send(json.dumps({"interrupted": "True"}))
                                    continue

                                if response.usage_metadata:
                                    usage = response.usage_metadata
                                    print(f'Used {usage.total_token_count} tokens in total.')

                                if response.session_resumption_update:
                                    update = response.session_resumption_update
                                    if update.resumable and update.new_handle:
                                        previous_session_handle = update.new_handle
                                        save_previous_session_handle(previous_session_handle)
                                        print(f"Resumed session update with handle: {previous_session_handle}")

                                if response.server_content and hasattr(response.server_content, 'output_transcription') and response.server_content.output_transcription is not None:
                                    await websocket.send(json.dumps({
                                        "transcription": {
                                            "text": response.server_content.output_transcription.text,
                                            "sender": "Gemini",
                                            "finished": response.server_content.output_transcription.finished
                                        }
                                    }))
                                if response.server_content and hasattr(response.server_content, 'input_transcription') and response.server_content.input_transcription is not None:
                                    await websocket.send(json.dumps({
                                        "transcription": {
                                            "text": response.server_content.input_transcription.text,
                                            "sender": "User",
                                            "finished": response.server_content.input_transcription.finished
                                        }
                                    }))

                                if response.server_content is None:
                                    continue
                                        
                                model_turn = response.server_content.model_turn
                                if model_turn:
                                    for part in model_turn.parts:
                                        if hasattr(part, 'text') and part.text is not None:
                                            await websocket.send(json.dumps({"text": part.text}))
                                        elif hasattr(part, 'inline_data') and part.inline_data is not None:
                                            try:
                                                audio_data = part.inline_data.data
                                                base64_audio = base64.b64encode(audio_data).decode('utf-8')
                                                await websocket.send(json.dumps({
                                                    "audio": base64_audio,
                                                }))
                                            except Exception as e:
                                                print(f"Error processing assistant audio: {e}")

                                if response.server_content and response.server_content.turn_complete:
                                    print('\n<Turn complete>')
                                    await websocket.send(json.dumps({
                                        "transcription": {
                                            "text": "",
                                            "sender": "Gemini",
                                            "finished": True
                                        }
                                    }))
                    except websockets.exceptions.ConnectionClosedOK:
                        print("Client connection closed normally (receive)")
                    except Exception as e:
                        print(f"Error receiving from Gemini: {e}")
                        await websocket.send(json.dumps({"error": str(e)}))
                    finally:
                        print("Gemini connection closed (receive)")

                send_task = asyncio.create_task(send_to_gemini())
                receive_task = asyncio.create_task(receive_from_gemini())
                await asyncio.gather(send_task, receive_task)
            except Exception as e:
                print(f"Error in session tasks: {e}")
                await websocket.send(json.dumps({"error": str(e)}))
    except Exception as e:
        print(f"Error in Gemini session: {e}")
        await websocket.send(json.dumps({"error": str(e)}))
    finally:
        print("Gemini session closed.")

async def main() -> None:
    try:
        server = await websockets.serve(
            gemini_session_handler,
            host="0.0.0.0",
            port=9085,  # Changed to 9085 to avoid conflict
            compression=None,
            reuse_address=True
        )
        print("Running websocket server on 0.0.0.0:9085...")
        await asyncio.Future()
    except OSError as e:
        print(f"Failed to start server on port 9085: {e}")
        print("Try a different port or close the application using the port.")
        print("To check processes using the port, run: netstat -aon | findstr :9085")
        print("Then terminate the process with: taskkill /PID <PID> /F")

if __name__ == "__main__":
    asyncio.run(main())