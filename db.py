"""
Database layer — SQLite, no external ORM
"""
import sqlite3, os, json
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DB_PATH       = os.path.join(BASE_DIR, 'platform.db')
USER_DATA_DIR = os.path.join(BASE_DIR, 'user_data')

# ── Bootstrap ──────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def init_db():
    os.makedirs(USER_DATA_DIR, exist_ok=True)
    with get_db() as db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS users (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                username     TEXT    UNIQUE NOT NULL,
                password_hash TEXT   NOT NULL,
                color        TEXT    DEFAULT '#00ff88',
                created_at   REAL    DEFAULT (strftime('%s','now'))
            );

            CREATE TABLE IF NOT EXISTS ai_models (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id      INTEGER NOT NULL,
                name         TEXT    NOT NULL,
                description  TEXT    DEFAULT '',
                architecture TEXT    NOT NULL,
                dataset      TEXT    DEFAULT 'spiral',
                n_classes    INTEGER DEFAULT 3,
                train_cfg    TEXT    NOT NULL,
                status       TEXT    DEFAULT 'idle',
                is_public    INTEGER DEFAULT 0,
                best_val_acc REAL    DEFAULT 0,
                best_val_loss REAL   DEFAULT 999,
                params_count INTEGER DEFAULT 0,
                epochs_done  INTEGER DEFAULT 0,
                created_at   REAL    DEFAULT (strftime('%s','now')),
                updated_at   REAL    DEFAULT (strftime('%s','now')),
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
        ''')
        db.commit()

# ── Users ──────────────────────────────────────────────────────

def create_user(username, password):
    h = generate_password_hash(password)
    try:
        with get_db() as db:
            db.execute('INSERT INTO users (username, password_hash) VALUES (?,?)', (username, h))
            db.commit()
            row = db.execute('SELECT id, username, color FROM users WHERE username=?', (username,)).fetchone()
            return dict(row)
    except sqlite3.IntegrityError:
        return None

def verify_user(username, password):
    with get_db() as db:
        row = db.execute('SELECT * FROM users WHERE username=?', (username,)).fetchone()
        if row and check_password_hash(row['password_hash'], password):
            return dict(row)
    return None

def get_user(user_id):
    with get_db() as db:
        row = db.execute('SELECT id, username, color, created_at FROM users WHERE id=?', (user_id,)).fetchone()
        return dict(row) if row else None

# ── Models ─────────────────────────────────────────────────────

def create_model(user_id, name, description, architecture, dataset, n_classes, train_cfg, params_count):
    with get_db() as db:
        cur = db.execute('''
            INSERT INTO ai_models
                (user_id, name, description, architecture, dataset, n_classes, train_cfg, params_count)
            VALUES (?,?,?,?,?,?,?,?)
        ''', (user_id, name, description,
              json.dumps(architecture), dataset, n_classes,
              json.dumps(train_cfg), params_count))
        db.commit()
        return cur.lastrowid

def get_user_models(user_id):
    with get_db() as db:
        rows = db.execute(
            'SELECT * FROM ai_models WHERE user_id=? ORDER BY updated_at DESC', (user_id,)
        ).fetchall()
        return [dict(r) for r in rows]

def get_model(model_id):
    with get_db() as db:
        row = db.execute('SELECT * FROM ai_models WHERE id=?', (model_id,)).fetchone()
        return dict(row) if row else None

def update_model_config(model_id, user_id, name, description, architecture,
                        dataset, n_classes, train_cfg, params_count):
    with get_db() as db:
        db.execute('''
            UPDATE ai_models
            SET name=?, description=?, architecture=?, dataset=?, n_classes=?,
                train_cfg=?, params_count=?, updated_at=strftime('%s','now')
            WHERE id=? AND user_id=?
        ''', (name, description, json.dumps(architecture), dataset, n_classes,
              json.dumps(train_cfg), params_count, model_id, user_id))
        db.commit()

def update_model_stats(model_id, best_val_acc, best_val_loss, epochs_done, status):
    with get_db() as db:
        db.execute('''
            UPDATE ai_models
            SET best_val_acc=?, best_val_loss=?, epochs_done=?,
                status=?, updated_at=strftime('%s','now')
            WHERE id=?
        ''', (best_val_acc, best_val_loss, epochs_done, status, model_id))
        db.commit()

def delete_model(model_id, user_id):
    with get_db() as db:
        db.execute('DELETE FROM ai_models WHERE id=? AND user_id=?', (model_id, user_id))
        db.commit()

def toggle_public(model_id, user_id):
    with get_db() as db:
        row = db.execute('SELECT is_public FROM ai_models WHERE id=? AND user_id=?',
                         (model_id, user_id)).fetchone()
        if not row:
            return None
        new_val = 1 - row['is_public']
        db.execute('UPDATE ai_models SET is_public=? WHERE id=?', (new_val, model_id))
        db.commit()
        return new_val

def get_public_models(limit=60):
    with get_db() as db:
        rows = db.execute('''
            SELECT m.id, m.name, m.description, m.dataset, m.n_classes,
                   m.best_val_acc, m.epochs_done, m.params_count,
                   m.architecture, m.status, m.updated_at,
                   u.username, u.color
            FROM ai_models m
            JOIN users u ON m.user_id = u.id
            WHERE m.is_public=1
            ORDER BY m.best_val_acc DESC, m.updated_at DESC
            LIMIT ?
        ''', (limit,)).fetchall()
        return [dict(r) for r in rows]

# ── File paths ─────────────────────────────────────────────────

def model_dir(user_id, model_id):
    d = os.path.join(USER_DATA_DIR, str(user_id), 'models', str(model_id))
    os.makedirs(d, exist_ok=True)
    return d

def model_weights_path(user_id, model_id):
    return os.path.join(model_dir(user_id, model_id), 'weights.npz')
