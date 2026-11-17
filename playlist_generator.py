"""
Dynamic Playlist Generator
Builds a Spotify playlist from user-defined parameters (genres, year range,
popularity, optional audio features) using the Spotify Web API via spotipy.

Setup:
    pip install -r requirements.txt
    export SPOTIPY_CLIENT_ID=...
    export SPOTIPY_CLIENT_SECRET=...
    export SPOTIPY_REDIRECT_URI=http://127.0.0.1:8888/callback

Example:
    python playlist_generator.py --genres indie,pop --years 2015-2025 \
        --size 30 --name "Study Mix" --sources top,saved,search
    python playlist_generator.py --genres "hip hop" --energy 0.6-1.0 --valence 0.4-1.0
"""

import argparse
import random
import sys

import spotipy
from spotipy.oauth2 import SpotifyOAuth

SCOPE = (
    "user-top-read user-library-read "
    "playlist-modify-private playlist-modify-public"
)

AUDIO_FEATURES = ["energy", "valence", "danceability", "acousticness", "tempo"]


def parse_range(text, cast=float):
    """'0.4-0.9' -> (0.4, 0.9)"""
    lo, hi = text.split("-")
    return cast(lo), cast(hi)


def get_client():
    return spotipy.Spotify(auth_manager=SpotifyOAuth(scope=SCOPE))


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
        except spotipy.SpotifyException:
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


def release_year(track):
    date = track.get("album", {}).get("release_date", "")
    return int(date[:4]) if date[:4].isdigit() else None


def apply_basic_filters(tracks, args, genre_map):
    wanted = [g.lower() for g in args.genres]
    seen, kept = set(), []
    for t in tracks:
        if not t or not t.get("id") or t["id"] in seen:
            continue
        seen.add(t["id"])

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


def main():
    p = argparse.ArgumentParser(description="Generate a Spotify playlist from parameters.")
    p.add_argument("--genres", default="", help="comma-separated, e.g. indie,pop")
    p.add_argument("--years", default=None, help="e.g. 2015-2025")
    p.add_argument("--popularity", default="0-100", help="e.g. 20-80")
    p.add_argument("--size", type=int, default=25, help="number of tracks")
    p.add_argument("--name", default="Generated Playlist")
    p.add_argument("--public", action="store_true")
    p.add_argument("--sources", default="top,saved,search",
                   help="any of: top, saved, search")
    p.add_argument("--dry-run", action="store_true", help="print tracks, don't create")
    for feat in AUDIO_FEATURES:
        p.add_argument(f"--{feat}", default=None,
                       help=f"{feat} range, e.g. 0.3-0.8" + (" (BPM)" if feat == "tempo" else ""))
    args = p.parse_args()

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
    genre_map = attach_artist_genres(sp, candidates) if args.genres else {}
    if args.genres and not any(genre_map.values()):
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

    desc = f"Generated by script. Genres: {', '.join(args.genres) or 'any'}"
    pl = create_playlist(sp, args.name, desc, args.public, [t["id"] for t in tracks])
    print(f"\nCreated: {pl['external_urls']['spotify']}")


if __name__ == "__main__":
    main()