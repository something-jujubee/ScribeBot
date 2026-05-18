import google.generativeai as genai
import os
import time

def select_key_frames(frame_paths, api_key, model_name="gemini-2.0-flash-lite"):
    """
    Sends video frames to Gemini vision model and asks it to select
    the most informative frames (text on screen, demonstrations, visual data).
    Returns a list of selected frame file paths.
    If vision fails or takes too long, falls back to empty list.
    """
    if not frame_paths:
        return []

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    # Limit to 10 frames max to avoid timeout
    frames_to_analyze = frame_paths[:10]

    uploaded = []
    try:
        for path in frames_to_analyze:
            f = genai.upload_file(path=path, mime_type="image/jpeg")
            # Wait for processing with a timeout
            attempts = 0
            while f.state.name == "PROCESSING" and attempts < 30:
                time.sleep(1)
                f = genai.get_file(f.name)
                attempts += 1
            uploaded.append(f)

        prompt = (
            "You are analyzing frames extracted from a short video. "
            "Look at ALL the provided images and select the 1 to 3 most informative frames. "
            "Prioritize frames that:\n"
            "1. Show text, slides, or UI on screen (NOT subtitles/CC)\n"
            "2. Show the person demonstrating something tangible (objects, screens, locations)\n"
            "3. Contain visual data like charts, maps, diagrams, or infographics\n"
            "Avoid frames that are just talking head shots with no visual information.\n\n"
            "Return ONLY the numbers of the selected frames as a comma-separated list. "
            "For example: '1, 5, 12'. If no frames are informative, return 'NONE'."
        )

        response = model.generate_content([prompt] + uploaded)
        raw = response.text.strip()

        # Cleanup
        for f in uploaded:
            try:
                genai.delete_file(f.name)
            except Exception:
                pass

        if raw.upper() == "NONE":
            return []

        import re
        numbers = re.findall(r'\b(\d+)\b', raw)
        selected = []
        for n in numbers:
            idx = int(n) - 1
            if 0 <= idx < len(frames_to_analyze):
                selected.append(frames_to_analyze[idx])
        return selected

    except Exception as e:
        # Cleanup on error
        for f in uploaded:
            try:
                genai.delete_file(f.name)
            except Exception:
                pass
        # Re-raise so main can decide fallback
        raise e
