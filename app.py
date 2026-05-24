import streamlit as st
import os
from dotenv import load_dotenv
from PIL import Image
import base64
import io
import requests

# LangChain imports
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Multi-Modal AI Hub",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multi-Modal AI Hub")
st.markdown("Developer-oriented interface for multi-modal AI operations")

# Sidebar for provider and model selection
st.sidebar.header("⚙️ Configuration")

# Provider selection
provider = st.sidebar.selectbox(
    "Select Provider",
    ["OpenAI", "Anthropic", "Google GenAI", "Groq", "OpenRouter"]
)

# Model selection based on provider
model_options = {
    "OpenAI": [
        "gpt-4o",           # Current flagship model
        "gpt-4o-mini",      # Fast and efficient
        "gpt-4-turbo",      # Legacy turbo model
        "gpt-3.5-turbo",    # Legacy model
        "o1-preview",       # Reasoning model
        "o1-mini"           # Smaller reasoning model
    ],
    "Anthropic": [
        "claude-3-5-sonnet-20241022",  # Latest Sonnet (Oct 2024)
        "claude-3-5-haiku-20241022",   # Latest Haiku (Oct 2024)
        "claude-3-opus-20240229",      # Opus (Feb 2024)
        "claude-3-sonnet-20240229",    # Sonnet (Feb 2024)
        "claude-3-haiku-20240307"      # Haiku (Mar 2024)
    ],
    "Google GenAI": [
        "gemini-2.5-flash",        # Latest fast model
        "gemini-2.5-pro",          # Latest pro model
        "gemini-2.0-flash",        # Stable 2.0 flash
        "gemini-3.5-flash",        # 3.5 flash
        "gemini-flash-latest",     # Latest flash (auto-updated)
        "gemini-pro-latest"        # Latest pro (auto-updated)
    ],
    "Groq": [
        "llama-3.3-70b-versatile",  # ✅ VERIFIED - Latest Llama 3.3
        "llama-3.1-8b-instant"      # ✅ VERIFIED - Fast 8B model
    ],
    "OpenRouter": [
        "openai/gpt-4o",
        "anthropic/claude-3.5-sonnet",
        "google/gemini-2.5-flash",
        "meta-llama/llama-3.3-70b-instruct"
    ]
}

# Image model options based on provider
image_model_options = {
    "OpenAI": ["gpt-image-2", "gpt-image-1.5", "gpt-image-1", "gpt-image-1-mini"],
    "Google GenAI": ["gemini-2.5-flash", "gemini-2.5-pro"],
    "Anthropic": [],
    "Groq": [],
    "OpenRouter": []
}

selected_model = st.sidebar.selectbox(
    "Select Text Model",
    model_options[provider]
)

# Show image model selection if provider supports it
if image_model_options[provider]:
    selected_image_model = st.sidebar.selectbox(
        "Select Image Model",
        image_model_options[provider]
    )
else:
    selected_image_model = None

# Temperature slider
temperature = st.sidebar.slider("Temperature", 0.0, 2.0, 0.7, 0.1)

# Max tokens
max_tokens = st.sidebar.number_input("Max Tokens", 100, 4096, 1024, 100)


def get_llm(provider, model, temperature, max_tokens):
    """Initialize LLM based on provider selection"""
    try:
        if provider == "OpenAI":
            return ChatOpenAI(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=os.getenv("OPENAI_API_KEY")
            )
        elif provider == "Anthropic":
            return ChatAnthropic(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=os.getenv("ANTHROPIC_API_KEY")
            )
        elif provider == "Google GenAI":
            return ChatGoogleGenerativeAI(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
        elif provider == "Groq":
            return ChatGroq(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                groq_api_key=os.getenv("GROQ_API_KEY")
            )
        elif provider == "OpenRouter":
            return ChatOpenAI(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1"
            )
    except Exception as e:
        st.error(f"Error initializing LLM: {str(e)}")
        return None


def image_to_base64(image):
    """Convert PIL Image to base64 string"""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


# Main content area with tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📝 Text → Text",
    "🖼️ Text → Image",
    "🔍 Image → Text",
    "🔊 Text → Audio",
    "📢 Audio → Text",
    "🎬 Video → Text"
])

# Tab 1: Text to Text
with tab1:
    st.header("Text → Text")
    st.markdown("Generate text responses using various LLM providers")
    
    text_input = st.text_area("Enter your prompt:", height=150, key="text_to_text")
    
    if st.button("Generate Response", key="btn_text_to_text"):
        if text_input:
            with st.spinner("Generating response..."):
                try:
                    llm = get_llm(provider, selected_model, temperature, max_tokens)
                    if llm:
                        messages = [HumanMessage(content=text_input)]
                        response = llm.invoke(messages)
                        st.success("Response generated!")
                        st.markdown("### Response:")
                        st.write(response.content)
                        
                        # Show metadata
                        with st.expander("Response Metadata"):
                            st.json({
                                "provider": provider,
                                "model": selected_model,
                                "temperature": temperature,
                                "max_tokens": max_tokens
                            })
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please enter a prompt")

# Tab 2: Text to Image
with tab2:
    st.header("Text → Image")
    st.markdown("Generate images from text descriptions")
    
    # Show which provider supports image generation
    if selected_image_model:
        st.info(f"✅ Using {provider} - Model: {selected_image_model}")
    else:
        st.warning(f"⚠️ {provider} does not support image generation. Please select OpenAI or Google GenAI.")
    
    image_prompt = st.text_area("Enter image description:", height=100, key="text_to_image")
    
    # Initialize default values
    image_size = "1024x1024"
    image_quality = "auto"
    num_images = 1
    
    # Show options based on provider
    if provider == "OpenAI" and selected_image_model:
        col1, col2 = st.columns(2)
        with col1:
            image_size = st.selectbox("Image Size", ["1024x1024", "1536x1024", "1024x1536", "2048x2048"])
        with col2:
            image_quality = st.selectbox("Quality", ["auto", "low", "medium", "high"])
    elif provider == "Google GenAI" and selected_image_model:
        col1, col2 = st.columns(2)
        with col1:
            image_size = st.selectbox("Image Size", ["1024x1024", "1536x1536"])
        with col2:
            num_images = st.selectbox("Number of Images", [1, 2, 3, 4])
    
    if st.button("Generate Image", key="btn_text_to_image"):
        if not selected_image_model:
            st.error(f"{provider} does not support image generation. Please select OpenAI or Google GenAI.")
        elif image_prompt:
            if provider == "OpenAI":
                with st.spinner(f"Generating image with {selected_image_model}..."):
                    try:
                        import openai
                        client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
                        
                        response = client.images.generate(
                            model=selected_image_model,
                            prompt=image_prompt,
                            size=image_size,
                            quality=image_quality,
                            n=1,
                        )
                        
                        st.success("Image generated!")
                        
                        # Debug: Check what we received
                        image_data = response.data[0]
                        
                        # Try to get the image URL or data
                        image_url = None
                        image_bytes = None
                        
                        if hasattr(image_data, 'url') and image_data.url:
                            # Image returned as URL
                            image_url = image_data.url
                            import requests
                            img_response = requests.get(image_url)
                            if img_response.status_code == 200:
                                image_bytes = img_response.content
                        elif hasattr(image_data, 'b64_json') and image_data.b64_json:
                            # Image returned as base64
                            import base64
                            image_bytes = base64.b64decode(image_data.b64_json)
                        
                        # Display the image
                        if image_bytes:
                            st.image(image_bytes, caption=image_prompt if image_prompt else "Generated Image")
                        elif image_url:
                            st.image(image_url, caption=image_prompt if image_prompt else "Generated Image")
                        else:
                            st.error("Could not retrieve image data. Response: " + str(response.data[0]))
                        
                        with st.expander("Image Details"):
                            details = {
                                "provider": "OpenAI",
                                "model": selected_image_model,
                                "prompt": image_prompt,
                                "size": image_size,
                                "quality": image_quality,
                            }
                            if image_url:
                                details["url"] = image_url
                            if image_bytes:
                                details["format"] = "Downloaded successfully"
                                details["size_bytes"] = len(image_bytes)
                            
                            # Debug info
                            details["response_attributes"] = dir(response.data[0])
                            st.json(details)
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        st.info("Make sure you have a valid OpenAI API key in your .env file")
                        
            elif provider == "Google GenAI":
                with st.spinner(f"Generating image with {selected_image_model}..."):
                    try:
                        import google.generativeai as genai
                        
                        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
                        
                        # Use selected image model
                        model = genai.GenerativeModel(selected_image_model)
                        
                        response = model.generate_content(
                            f"Generate an image: {image_prompt}",
                            generation_config=genai.types.GenerationConfig(
                                temperature=0.4,
                            )
                        )
                        
                        # Check if image was generated
                        if response.parts:
                            for part in response.parts:
                                if hasattr(part, 'inline_data'):
                                    import base64
                                    image_data = base64.b64decode(part.inline_data.data)
                                    st.success("Image generated!")
                                    if image_data:
                                        st.image(image_data, caption=image_prompt if image_prompt else "Generated Image")
                                    
                                    with st.expander("Image Details"):
                                        st.json({
                                            "provider": "Google GenAI",
                                            "model": selected_image_model,
                                            "prompt": image_prompt,
                                            "size": image_size
                                        })
                                    break
                        else:
                            st.warning("Google Imagen is not available with your current API key. Try using OpenAI instead.")
                            st.info("Note: Google's image generation may require specific API access.")
                            
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        st.info("Google Imagen may not be available. Try using OpenAI for image generation.")
        else:
            st.warning("Please enter an image description")

# Tab 3: Image to Text
with tab3:
    st.header("Image → Text")
    st.markdown("Analyze images and generate descriptions using vision models")
    
    uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"], key="image_to_text")
    image_question = st.text_input("Ask a question about the image (optional):", key="image_question")
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        if st.button("Analyze Image", key="btn_image_to_text"):
            with st.spinner("Analyzing image..."):
                try:
                    # Convert image to base64
                    img_base64 = image_to_base64(image)
                    
                    # Prepare prompt
                    prompt = image_question if image_question else "Describe this image in detail."
                    
                    # Use vision-capable models
                    if provider == "OpenAI":
                        llm = ChatOpenAI(
                            model="gpt-4o",
                            temperature=temperature,
                            max_tokens=max_tokens,
                            api_key=os.getenv("OPENAI_API_KEY")
                        )
                        message = HumanMessage(
                            content=[
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{img_base64}"}
                                }
                            ]
                        )
                        response = llm.invoke([message])
                        st.success("Analysis complete!")
                        st.markdown("### Analysis:")
                        st.write(response.content)
                        
                    elif provider == "Anthropic":
                        llm = ChatAnthropic(
                            model="claude-3-5-sonnet-20241022",
                            temperature=temperature,
                            max_tokens=max_tokens,
                            api_key=os.getenv("ANTHROPIC_API_KEY")
                        )
                        message = HumanMessage(
                            content=[
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{img_base64}"}
                                }
                            ]
                        )
                        response = llm.invoke([message])
                        st.success("Analysis complete!")
                        st.markdown("### Analysis:")
                        st.write(response.content)
                        
                    elif provider == "Google GenAI":
                        llm = ChatGoogleGenerativeAI(
                            model="gemini-2.5-flash",
                            temperature=temperature,
                            max_tokens=max_tokens,
                            google_api_key=os.getenv("GOOGLE_API_KEY")
                        )
                        message = HumanMessage(
                            content=[
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{img_base64}"}
                                }
                            ]
                        )
                        response = llm.invoke([message])
                        st.success("Analysis complete!")
                        st.markdown("### Analysis:")
                        st.write(response.content)
                    else:
                        st.warning(f"{provider} may not support vision capabilities. Try OpenAI, Anthropic, or Google GenAI.")
                        
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# Tab 4: Text to Audio
with tab4:
    st.header("Text → Audio")
    st.markdown("Convert text to speech using OpenAI TTS")
    
    tts_text = st.text_area("Enter text to convert to speech:", height=150, key="text_to_audio")
    
    col1, col2 = st.columns(2)
    with col1:
        voice = st.selectbox("Voice", ["alloy", "echo", "fable", "onyx", "nova", "shimmer"])
    with col2:
        tts_model = st.selectbox("TTS Model", ["tts-1", "tts-1-hd"])
    
    if st.button("Generate Audio", key="btn_text_to_audio"):
        if tts_text:
            with st.spinner("Generating audio..."):
                try:
                    import openai
                    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
                    
                    response = client.audio.speech.create(
                        model=tts_model,
                        voice=voice,
                        input=tts_text
                    )
                    
                    # Save audio to bytes
                    audio_bytes = response.content
                    
                    st.success("Audio generated!")
                    st.audio(audio_bytes, format="audio/mp3")
                    
                    # Download button
                    st.download_button(
                        label="Download Audio",
                        data=audio_bytes,
                        file_name="generated_audio.mp3",
                        mime="audio/mp3"
                    )
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("Make sure you have a valid OpenAI API key for TTS")
        else:
            st.warning("Please enter text to convert")

# Tab 5: Audio to Text
with tab5:
    st.header("Audio → Text")
    st.markdown("Transcribe audio files using Whisper")
    
    audio_file = st.file_uploader("Upload an audio file", type=["mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm"], key="audio_to_text")
    
    if audio_file is not None:
        # Safely get the audio format
        audio_format = "audio/mp3"  # default
        if audio_file.type:
            audio_format = f"audio/{audio_file.type.split('/')[-1]}"
        st.audio(audio_file, format=audio_format)
        
        if st.button("Transcribe Audio", key="btn_audio_to_text"):
            with st.spinner("Transcribing audio..."):
                try:
                    import openai
                    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
                    
                    # Reset file pointer
                    audio_file.seek(0)
                    
                    transcript = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=audio_file
                    )
                    
                    st.success("Transcription complete!")
                    st.markdown("### Transcript:")
                    st.write(transcript.text)
                    
                    # Copy button
                    st.text_area("Copy transcript:", transcript.text, height=150)
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("Make sure you have a valid OpenAI API key for Whisper")

# Tab 6: Video to Text
with tab6:
    st.header("Video → Text")
    st.markdown("Extract frames from video and analyze with vision models")
    
    st.info("📹 Video analysis workflow: Upload video → Extract frames → Analyze with vision model")
    
    video_file = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi"], key="video_to_text")
    video_question = st.text_input("What would you like to know about the video?", key="video_question")
    
    if video_file is not None:
        st.video(video_file)
        
        st.warning("⚠️ Note: Full video processing requires additional libraries (opencv-python, moviepy). This is a simplified implementation.")
        
        if st.button("Analyze Video", key="btn_video_to_text"):
            st.info("Video analysis would extract frames and analyze them. For full implementation, install: pip install opencv-python moviepy")
            st.code("""
# Example implementation:
import cv2
import tempfile

# Save uploaded video
with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
    tmp_file.write(video_file.read())
    video_path = tmp_file.name

# Extract frames
cap = cv2.VideoCapture(video_path)
frames = []
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if frame_count % 30 == 0:  # Extract every 30th frame
        frames.append(frame)
    frame_count += 1

cap.release()

# Analyze frames with vision model
# ... (similar to image analysis)
            """, language="python")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 Provider Capabilities")

# Show what each provider supports
if provider == "OpenAI":
    st.sidebar.markdown("""
    ✅ Text Generation  
    ✅ Image Generation (GPT Image 1.5/2)  
    ✅ Vision (Image Analysis)  
    ✅ Audio (TTS & Whisper)
    """)
elif provider == "Google GenAI":
    st.sidebar.markdown("""
    ✅ Text Generation  
    ⚠️ Image Generation (Limited)  
    ✅ Vision (Image Analysis)  
    ❌ Audio
    """)
elif provider == "Anthropic":
    st.sidebar.markdown("""
    ✅ Text Generation  
    ❌ Image Generation  
    ✅ Vision (Image Analysis)  
    ❌ Audio
    """)
elif provider == "Groq":
    st.sidebar.markdown("""
    ✅ Text Generation  
    ❌ Image Generation  
    ❌ Vision  
    ❌ Audio
    """)
elif provider == "OpenRouter":
    st.sidebar.markdown("""
    ✅ Text Generation  
    ⚠️ Depends on model  
    ⚠️ Depends on model  
    ❌ Audio
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 API Keys Required")
st.sidebar.markdown("""
- OpenAI: Text, Image, Audio
- Anthropic: Text, Vision
- Google GenAI: Text, Vision
- Groq: Text
- OpenRouter: Text
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ About")
st.sidebar.markdown("Multi-modal AI Hub built with Streamlit and LangChain")
