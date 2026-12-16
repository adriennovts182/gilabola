# GilaBola — football match predictions web app

An installable web app (PWA): works on Android, iPhone, Windows and Mac, has its own icon, opens full-screen, and keeps working offline with the last predictions it loaded.

## What's in this folder
- `site/` — the app itself. Upload the **contents** of this folder to any static web host.
  - `index.html` — the app
  - `data.json` — the predictions (the only file that changes each day)
  - `manifest.webmanifest`, `sw.js`, `icons/` — what makes it installable and offline-capable
- `model.py`, `inputs.py` — the prediction model and the inputs it ran on
- `build_site.py`, `template.html`, `base.css`, `team.js` — rebuild `site/` from a new `predictions.json`

## Put it online (free)
**GitHub Pages (recommended, allows automatic daily updates)**
1. Create a free account at github.com and a new **public** repository called `gilabola`.
2. Upload the contents of `site/` to the repository (Add file → Upload files).
3. Settings → Pages → Source: *Deploy from a branch*, branch `main`, folder `/ (root)` → Save.
4. After a minute your app is live at `https://<your-username>.github.io/gilabola/`.

**Netlify Drop (quickest, manual updates)**
Go to app.netlify.com/drop and drag the `site` folder onto the page. You get a link straight away. To update, drag a new `site` folder again.

## Installing the app
- **Android (Chrome):** open the link → tap **Install GilaBola** on the page, or ⋮ → *Install app*.
- **iPhone (Safari):** open the link → Share → **Add to Home Screen**.
- **Windows/Mac (Chrome or Edge):** open the link → click the install icon in the address bar, or the **Install GilaBola** button.

## Note
Predictions are probabilities, not guarantees, and are not betting advice. The app shows data from Sportradar, Opta (when published) and published xG tables; check each provider's terms before publishing their data on a public site.
