from urllib.parse import urlparse, parse_qs
def extract_video_id(url):
    parsed_url = urlparse(url)

    if parsed_url.hostname in ("www.youtube.com", "youtube.com", "m.youtube.com"):
        return parse_qs(parsed_url.query).get("v", [None])[0]

    elif parsed_url.hostname == "youtu.be":
        return parsed_url.path.lstrip("/")

    else:
        raise ValueError("Not a recognised YouTube URL")
from youtube_transcript_api import YouTubeTranscriptApi
def fetch_transcript(video_id: str, languages =("en",)):
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id, languages=list(languages))
    return transcript

def build_full_text(transcript):
    full_text = ""
    offsets = [] # character position where each snippets starts
    times = [] # start time of each snippets
    for snippet in transcript:
        offsets.append(len(full_text))
        times.append(snippet.start)
        full_text+= " ".join(snippet.text.split()) + " "
    return full_text, offsets, times

from bisect import bisect_right
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_transcript(transcript, video_id):
    full_text, offsets, times = build_full_text(transcript)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap=150,
        add_start_index = True,
    )

    chunks = splitter.create_documents(
        [full_text],
        metadatas=[{"video_id": video_id}],
        )
    for chunk in chunks:
        position = chunk.metadata["start_index"]
        snippet_number = bisect_right(offsets, position) -1
        chunk.metadata["start_time"] = int(times[snippet_number])

    return chunks
