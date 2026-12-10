# Putting Fingerprint online (Render, free)

You get a public HTTPS link like `https://fingerprint-xxxx.onrender.com` that anyone can open.
Everything is already prepared: `Dockerfile`, `render.yaml`, production server (gunicorn), health check.

## 1. Put the project on GitHub (once)
1. Create a free account at github.com if you don't have one.
2. Click **New repository**, name it `fingerprint`, keep it **Public** or **Private**, and create it **without** a README.
3. In the VS Code terminal, inside the `fingerprint` folder:
   ```
   git init
   git add .
   git commit -m "Fingerprint: keystroke-based Parkinson's screening prototype"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/fingerprint.git
   git push -u origin main
   ```
   `.gitignore` already keeps out `venv/`, `models/`, the database and the secret key.

## 2. Deploy on Render (once)
1. Create a free account at render.com (signing in with GitHub is easiest).
2. Click **New → Blueprint**, pick your `fingerprint` repository, then **Apply**.
3. Render reads `render.yaml`, builds the Docker image and trains the models during the build
   (about 5–10 minutes the first time). It also generates a random `FINGERPRINT_SECRET` for you.
4. When the status turns **Live**, open the link shown at the top. Check `…/healthz` shows `"ok": true`.

## 3. Updating later
Commit and push again (`git add . && git commit -m "…" && git push`). Render redeploys automatically.

## Good to know (free plan)
- The service **sleeps after ~15 minutes without visitors**; the first visit after that takes about a minute to wake up.
  Open the link a few minutes before a demo.
- Data is stored in SQLite inside the container, so **accounts and tests reset on every redeploy**.
  That is fine for a demo; a paid persistent disk (mount it at `/data`) keeps data permanently.
- The all-day agent works with the online version too: on the Monitor page, the command it shows already
  contains your public address.

## Settings (environment variables)
| Variable | Meaning |
| --- | --- |
| `PRODUCTION=1` | Secure (HTTPS-only) cookies, HSTS header, trusts Render's proxy |
| `FINGERPRINT_SECRET` | Key that signs login sessions. Required in production (Render generates it) |
| `FINGERPRINT_DB` | Database file path (the image uses `/data/fingerprint.db`) |
| `PORT` | Set by Render automatically |

## Run the production image yourself (optional, needs Docker Desktop)
```
docker build -t fingerprint .
docker run -p 10000:10000 -e FINGERPRINT_SECRET=change-me -e PRODUCTION=0 fingerprint
```
Then open http://127.0.0.1:10000 (`PRODUCTION=0` because there is no HTTPS locally).
