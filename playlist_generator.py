"""
Dynamic Playlist Generator
Builds a Spotify playlist from user-defined parameters (genres, year range,
popularity, optional audio features) using the Spotify Web API via spotipy.

Setup:
    pip install -r requirements.txt
    export SPOTIPY_CLIENT_ID=...
    export SPOTIPY_CLIENT_SECRET=...
    export SPOTIPY_REDIRECT_URI=http://127.0.0.1:8888/callback

Natural-language mode (optional) runs a local LLM through Ollama:
    brew install ollama          (or download from ollama.com)
    ollama pull gemma4:e4b
    pip install ollama
The Ollama app has to be running when you use --prompt.

Example:
    python playlist_generator.py --genres indie,pop --years 2015-2025 \
        --size 30 --name "Study Mix" --sources top,saved,search
    python playlist_generator.py --genres "hip hop" --energy 0.6-1.0 --valence 0.4-1.0
    python playlist_generator.py --prompt "chill indie songs from the 2010s for studying"
    python playlist_generator.py --prompt "upbeat workout rap" --size 40 --dry-run
    python playlist_generator.py --prompt "sad acoustic" --model llama3.2 --dry-run

Flags you type yourself always override what the LLM picks from --prompt.
"""

import argparse
import datetime
import json
import logging
import random
import re
import sys

import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyOAuth

load_dotenv()

from db import get_connection, create_tables, save_playlist, save_track, get_history

SCOPE = (
    "user-top-read user-library-read "
    "playlist-modify-private playlist-modify-public"
)

AUDIO_FEATURES = ["energy", "valence", "danceability", "acousticness", "tempo"]

LLM_MODEL = "gemma4:e4b"  # any model you've pulled with `ollama pull`
CURRENT_YEAR = datetime.date.today().year

# valid (min, max) for each range filter; used to clamp whatever the LLM returns
RANGE_LIMITS = {
    "years": (1900, CURRENT_YEAR),
    "energy": (0.0, 1.0),
    "valence": (0.0, 1.0),
    "danceability": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "tempo": (40.0, 250.0),
}


def parse_range(text, cast=float):
    """'0.4-0.9' -> (0.4, 0.9)"""
    lo, hi = text.split("-")
    return cast(lo), cast(hi)


def get_client():
    return spotipy.Spotify(auth_manager=SpotifyOAuth(scope=SCOPE), retries=0, status_retries=0)

# ---------- natural-language prompt -> filters ----------

def range_schema(item_type, desc):
    return {
        "type": "array",
        "items": {"type": item_type},
        "minItems": 2,
        "maxItems": 2,
        "description": desc,
    }


FILTER_SCHEMA = {
    "type": "object",
    "properties": {
        "genres": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Spotify-style genre names, lowercase, e.g. 'indie', 'hip hop', 'lo-fi'",
        },
        "years": range_schema("integer", "release year range [start, end]"),
        "energy": range_schema("number", "0-1; low = calm, high = intense"),
        "valence": range_schema("number", "0-1; low = sad/dark, high = happy/upbeat"),
        "danceability": range_schema("number", "0-1"),
        "acousticness": range_schema("number", "0-1; high = acoustic"),
        "tempo": range_schema("number", "BPM range, e.g. [120, 160] for running"),
        "size": {"type": "integer", "description": "number of tracks, only if the user says"},
        "name": {"type": "string", "description": "short, fitting playlist title"},
    },
}


SYSTEM_PROMPT = f"""You turn music requests into playlist filters. The current year is {CURRENT_YEAR}.
Only include filters the request actually implies; leave the rest out instead of guessing.

Audio-feature filters (energy, valence, etc.) are often unavailable, so the genres
list must carry the mood or activity on its own:
- Don't use broad genres like "indie", "pop", "rock" or "hip hop" by themselves.
  Pick specific subgenres that fit BOTH the style the user names and the mood.
- Examples:
  chill indie for studying -> "indie folk", "bedroom pop", "dream pop"
  indie for the gym        -> "indie rock", "garage rock", "dance punk"
  rap for working out      -> "trap", "drill", "hardcore hip hop"
  sad songs                -> "sad indie", "slowcore", "acoustic"
  party                    -> "dance pop", "house", "edm"
- Use 2-4 genres total, all lowercase.

Era: if the request doesn't mention one, set years to [{CURRENT_YEAR - 15}, {CURRENT_YEAR}],
because many subgenre tags (e.g. "garage rock") also cover much older music. Only go older
when the request implies it ("classic", "oldies", "80s", etc.)."""


def parse_prompt(text, model=LLM_MODEL):
    """Send the request to a local LLM and get back a dict of raw filters.

    `format` makes Ollama constrain the output to FILTER_SCHEMA, so the reply
    is always valid JSON in that shape.
    """
    import ollama

    client = ollama.Client(timeout=120)
    res = client.chat(
        model=model,
        messages=[
            {"role": "system",
             "content": SYSTEM_PROMPT + "\nReply as JSON matching this schema:\n" + json.dumps(FILTER_SCHEMA)},
            {"role": "user", "content": text},
        ],
        format=FILTER_SCHEMA,
        # num_predict caps the reply length so a model stuck in a loop can't hang forever
        options={"temperature": 0, "num_predict": 2000},
    )
    content = res.message.content
    if not content:
        raise ValueError(f"empty reply (done_reason={res.done_reason}, tokens={res.eval_count})")
    return json.loads(content)


def clean_range(val, limits, cast):
    """Clamp a [lo, hi] pair into limits and fix the order. None if unusable."""
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        return None
    try:
        lo, hi = cast(val[0]), cast(val[1])
    except (TypeError, ValueError):
        return None
    lo = max(limits[0], min(lo, limits[1]))
    hi = max(limits[0], min(hi, limits[1]))
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


def validate_filters(raw):
    """Keep only known, well-formed filters from the LLM output."""
    out = {}

    genres = raw.get("genres")
    if isinstance(genres, list):
        genres = [g.strip().lower() for g in genres if isinstance(g, str) and g.strip()]
        if genres:
            out["genres"] = genres[:5]

    for key, limits in RANGE_LIMITS.items():
        cast = int if key == "years" else float
        r = clean_range(raw.get(key), limits, cast)
        if r:
            out[key] = r

    size = raw.get("size")
    if isinstance(size, int) and not isinstance(size, bool):
        out["size"] = max(1, min(size, 100))

    name = raw.get("name")
    if isinstance(name, str) and name.strip():
        out["name"] = name.strip()[:100]

    return out


def apply_prompt_filters(args, filters):
    """Fill in any filter the user didn't set explicitly (flags win)."""
    if args.genres is None and "genres" in filters:
        args.genres = ",".join(filters["genres"])
    if args.size is None and "size" in filters:
        args.size = filters["size"]
    if args.name is None and "name" in filters:
        args.name = filters["name"]
    for key in RANGE_LIMITS:
        if getattr(args, key) is None and key in filters:
            lo, hi = filters[key]
            setattr(args, key, f"{lo}-{hi}")


# ---------- candidate sources ----------

def from_top_tracks(sp):
    tracks = []
    for term in ("short_term", "medium_term", "long_term"):
        tracks += sp.current_user_top_tracks(limit=50, time_range=term)["items"]
    return tracks


def from_saved_tracks(sp, max_tracks=200):
    tracks = []
    for offset in range(0, max_tracks, 50):
        items = sp.current_user_saved_tracks(limit=50, offset=offset)["items"]
        if not items:
            break
        tracks += [i["track"] for i in items]
    return tracks


def from_search(sp, genres, year_range, pages=5):
    tracks = []
    for genre in genres:
        query = f'genre:"{genre}"'
        if year_range:
            query += f" year:{year_range[0]}-{year_range[1]}"
        for page in range(pages):
            try:
                res = sp.search(q=query, type="track", limit=10, offset=page * 10)
            except spotipy.SpotifyException as e:
                print(f"  search failed for '{genre}': {e}")
                break
            items = res["tracks"]["items"]
            if not items:
                break
            tracks += items
    return tracks


# ---------- filtering ----------

def attach_artist_genres(sp, tracks):
    """Map track id -> set of genres from the track's artists."""
    artist_ids = list({a["id"] for t in tracks for a in t["artists"] if a.get("id")})
    artist_genres = {}
    for i in range(0, len(artist_ids), 50):
        try:
            for a in sp.artists(artist_ids[i:i + 50])["artists"]:
                if a:
                    artist_genres[a["id"]] = set(a.get("genres", []))
        except spotipy.SpotifyException as e:
            wait = (e.headers or {}).get("Retry-After")
            print(f"  genre lookup failed: status {e.http_status}, retry after {wait}s")
            return {}
    out = {}
    for t in tracks:
        g = set()
        for a in t["artists"]:
            g |= artist_genres.get(a.get("id"), set())
        out[t["id"]] = g
    return out


def matches_genre(track_genres, wanted):
    if not wanted:
        return True
    return any(w in g for w in wanted for g in track_genres)


VERSION_TAG = re.compile(
    r"\s*[(\[][^)\]]*\b(remaster(ed)?|version|edit|mono|stereo|live)\b[^)\]]*[)\]]",
    re.IGNORECASE,
)


def song_key(track):
    """Same song released as a single and on an album has different ids,
    so also compare on (title without version tags, first artist)."""
    title = track.get("name", "").split(" - ")[0]
    title = VERSION_TAG.sub("", title).strip().lower()
    artists = track.get("artists") or [{}]
    return title, artists[0].get("name", "").lower()


def release_year(track):
    date = track.get("album", {}).get("release_date", "")
    return int(date[:4]) if date[:4].isdigit() else None


def apply_basic_filters(tracks, args, genre_map):
    wanted = [g.lower() for g in args.genres]
    seen, seen_songs, kept = set(), set(), []
    for t in tracks:
        if not t or not t.get("id") or t["id"] in seen:
            continue
        seen.add(t["id"])
        key = song_key(t)
        if key in seen_songs:
            continue
        seen_songs.add(key)

        pop = t.get("popularity")
        if pop is not None and not (args.popularity[0] <= pop <= args.popularity[1]):
            continue

        yr = release_year(t)
        if args.years and yr and not (args.years[0] <= yr <= args.years[1]):
            continue

        # only enforce genre on tracks that came from top/saved; search
        # results were already genre-queried. If genre data is unavailable
        # (empty map) skip the check rather than dropping everything.
        if genre_map and wanted and not matches_genre(genre_map.get(t["id"], set()), wanted):
            if t.get("_source") != "search":
                continue

        kept.append(t)
    return kept


def apply_audio_filters(sp, tracks, ranges):
    """Filter by audio features if the endpoint is available to this app."""
    if not ranges:
        return tracks
    kept = []
    try:
        for i in range(0, len(tracks), 100):
            batch = tracks[i:i + 100]
            feats = sp.audio_features([t["id"] for t in batch])
            for t, f in zip(batch, feats):
                if not f:
                    continue
                if all(lo <= f[name] <= hi for name, (lo, hi) in ranges.items()):
                    kept.append(t)
        return kept
    except spotipy.SpotifyException:
        print("Audio features endpoint isn't available for this app "
              "(Spotify restricted it for new apps). Skipping those filters.")
        return tracks


# ---------- playlist creation ----------

def create_playlist(sp, name, description, public, track_ids):
    user_id = sp.current_user()["id"]
    try:
        pl = sp.current_user_playlist_create(name, public=public, description=description)
    except AttributeError:
        pl = sp.user_playlist_create(user_id, name, public=public, description=description)
    for i in range(0, len(track_ids), 100):
        sp.playlist_add_items(pl["id"], track_ids[i:i + 100])
    return pl


def save_to_db(args, audio_ranges, tracks):
    """Record a created playlist and its tracks in the local database."""
    request = args.prompt or " ".join(sys.argv[1:]) or "no filters"
    used_filters = {"genres": args.genres, "years": args.years, "size": args.size, **audio_ranges}
    conn = get_connection()
    create_tables(conn)
    playlist_id = save_playlist(conn, request, json.dumps(used_filters))
    for t in tracks:
        save_track(conn, playlist_id, t["name"], t["artists"][0]["name"])
    conn.close()


def print_history():
    conn = get_connection()
    create_tables(conn)
    for playlist_id, request, count in get_history(conn):
        print(f"{playlist_id:>3}. {request} ({count} tracks)")
    conn.close()


def main():
    p = argparse.ArgumentParser(description="Generate a Spotify playlist from parameters.")
    p.add_argument("--prompt", default=None,
                   help='describe the playlist in plain English, e.g. "sad acoustic songs"')
    p.add_argument("--model", default=LLM_MODEL, help="Ollama model to use with --prompt")
    # defaults are None so we can tell which flags the user actually typed
    p.add_argument("--genres", default=None, help="comma-separated, e.g. indie,pop")
    p.add_argument("--years", default=None, help="e.g. 2015-2025")
    p.add_argument("--popularity", default=None,
                   help="e.g. 20-80 (default 0-100). Spotify stopped returning popularity "
                        "for new apps in 2026, so this may have no effect.")
    p.add_argument("--size", type=int, default=None, help="number of tracks (default 25)")
    p.add_argument("--name", default=None, help='default "Generated Playlist"')
    p.add_argument("--public", action="store_true")
    p.add_argument("--sources", default="top,saved,search",
                   help="any of: top, saved, search")
    p.add_argument("--dry-run", action="store_true", help="print tracks, don't create")
    for feat in AUDIO_FEATURES:
        p.add_argument(f"--{feat}", default=None,
                       help=f"{feat} range, e.g. 0.3-0.8" + (" (BPM)" if feat == "tempo" else ""))
    p.add_argument("--history", action="store_true", help="list past playlists and exit")
    args = p.parse_args()

    if args.history:
        print_history()
        return

    # spotipy logs every 403 from restricted endpoints; our own messages cover those
    logging.getLogger("spotipy").setLevel(logging.CRITICAL)

    if args.prompt:
        print("Reading your request...")
        try:
            filters = validate_filters(parse_prompt(args.prompt, args.model))
        except ImportError:
            print("--prompt needs the ollama package: pip install ollama")
            sys.exit(1)
        except Exception as e:
            print(f"Couldn't parse the request with the LLM: {e}")
            print(f"Make sure the Ollama app is running and you've run `ollama pull {args.model}`.")
            sys.exit(1)
        if not filters:
            print("The LLM didn't pick out any filters. Try being more specific.")
            sys.exit(1)
        print(f"  filters: {filters}")
        apply_prompt_filters(args, filters)

    # fill in defaults for anything still unset
    if args.genres is None:
        args.genres = ""
    if args.popularity is None:
        args.popularity = "0-100"
    if args.size is None:
        args.size = 25
    if args.name is None:
        args.name = "Generated Playlist"

    args.genres = [g.strip() for g in args.genres.split(",") if g.strip()]
    args.years = parse_range(args.years, int) if args.years else None
    args.popularity = parse_range(args.popularity, int)
    sources = [s.strip() for s in args.sources.split(",")]

    audio_ranges = {}
    for feat in AUDIO_FEATURES:
        val = getattr(args, feat)
        if val:
            audio_ranges[feat] = parse_range(val)

    sp = get_client()

    candidates = []
    if "top" in sources:
        print("Pulling your top tracks...")
        for t in from_top_tracks(sp):
            t["_source"] = "top"
            candidates.append(t)
    if "saved" in sources:
        print("Pulling your saved tracks...")
        for t in from_saved_tracks(sp):
            t["_source"] = "saved"
            candidates.append(t)
    if "search" in sources and args.genres:
        print("Searching by genre...")
        for t in from_search(sp, args.genres, args.years):
            t["_source"] = "search"
            candidates.append(t)

    print(f"{len(candidates)} candidate tracks")
    needs_genres = args.genres and any(t["_source"] != "search" for t in candidates)
    genre_map = attach_artist_genres(sp, candidates) if needs_genres else {}
    if needs_genres and not any(genre_map.values()):
        print("Artist genre data isn't available for this app, so top/saved "
              "tracks can't be genre-filtered. Using genre search results only.")
        candidates = [t for t in candidates if t.get("_source") == "search"]
    tracks = apply_basic_filters(candidates, args, genre_map)
    tracks = apply_audio_filters(sp, tracks, audio_ranges)
    print(f"{len(tracks)} tracks after filtering")

    if not tracks:
        print("Nothing matched. Try loosening the filters or adding more sources.")
        sys.exit(1)

    random.shuffle(tracks)
    tracks = tracks[:args.size]

    for i, t in enumerate(tracks, 1):
        artists = ", ".join(a["name"] for a in t["artists"])
        print(f"{i:>2}. {t['name']} - {artists}")

    if args.dry_run:
        return

    if args.prompt:
        desc = f"Generated from: {args.prompt}"[:300]
    else:
        desc = f"Generated by script. Genres: {', '.join(args.genres) or 'any'}"
    pl = create_playlist(sp, args.name, desc, args.public, [t["id"] for t in tracks])
    print(f"\nCreated: {pl['external_urls']['spotify']}")
    save_to_db(args, audio_ranges, tracks)


if __name__ == "__main__":
    main()