import sqlite3

DB_FILE = "vibe_check.db"

def get_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def create_tables(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS playlists (
            id INTEGER PRIMARY KEY,
            request TEXT NOT NULL,
            filters TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tracks (
            id INTEGER PRIMARY KEY,
            playlist_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            artist TEXT NOT NULL,
            FOREIGN KEY (playlist_id) REFERENCES playlists(id)
        )
    """)
    conn.commit()

def save_playlist(conn, request, filters):
    cursor = conn.execute(
        "INSERT INTO playlists (request, filters) VALUES (?, ?)",
        (request, filters)
    )
    conn.commit()
    return cursor.lastrowid
def save_track(conn, playlist_id, name, artist):
    conn.execute(
        "INSERT INTO tracks (playlist_id, name, artist) VALUES (?, ?, ?)",
        (playlist_id, name, artist)
    )
    conn.commit()

def get_tracks(conn, playlist_id):
    return conn.execute(
        "SELECT name, artist FROM tracks WHERE playlist_id = ?",
        (playlist_id,)
    ).fetchall()

def get_history(conn):
    return conn.execute("""
        SELECT playlists.id, playlists.request, COUNT(tracks.id)
        FROM playlists
        LEFT JOIN tracks ON tracks.playlist_id = playlists.id
        GROUP BY playlists.id
        ORDER BY playlists.id DESC
    """).fetchall()

if __name__ == "__main__":
    conn = get_connection()
    create_tables(conn)
    playlist_id = save_playlist(conn, "chill rainy day songs", '{"mood": "chill"}')
    save_track(conn, playlist_id, "Test Song", "Test Artist")
    save_track(conn, playlist_id, "Another Song", "Another Artist")
    print("tracks:", get_tracks(conn, playlist_id))
    print("history:", get_history(conn))
    conn.close()