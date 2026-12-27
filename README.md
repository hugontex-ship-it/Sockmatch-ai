# SockMatch AI — Android project starter

This version adds automatic sock detection and pair suggestions using a vision AI service. It is a source project, **not a compiled APK**.

## What it does
- Take a photo or choose one from the gallery.
- Upload it to your own backend.
- Ask a vision model to detect socks, return bounding boxes, and suggest pairs.
- Draw numbered boxes and list pairs/unmatched socks.

## Run the AI backend
Requirements: Node.js 20+ and an OpenAI API key.
1. Copy `.env.example` to `.env`.
2. Put your API key in `.env` as `OPENAI_API_KEY`. Never put this key in the Android app or public frontend.
3. Run `npm install`
4. Run `npm start`
5. Open `http://localhost:3000` for local browser testing.

For phone use, deploy this Node server to an HTTPS host. Before building Android, edit `public/index.html` and set `window.SOCKMATCH_API_BASE` to your backend URL (for example `https://api.yourdomain.com`) before the app code runs. Add your app origin to `CORS_ORIGIN` on the backend. The photo is sent to that server and then to the configured AI provider. Check the provider's data policies before use.

## Build Android APK
Requirements: Android Studio, Android SDK, JDK 17, Node.js.
1. Install dependencies: `npm install`
2. Add the Android wrapper: `npx cap add android`
3. Sync: `npx cap sync android`
4. Open Android Studio: `npx cap open android`
5. In Android Studio choose **Build > Build Bundle(s) / APK(s) > Build APK(s)**.
6. For a release APK, configure your own signing key in Android Studio and choose **Generate Signed Bundle / APK**.

The generated debug APK is usually at `android/app/build/outputs/apk/debug/app-debug.apk`.

## Important implementation notes
- The AI model is a general vision model, not a dedicated sock detector. It can miss socks, confuse overlapping items, or suggest incorrect pairs. Use a clear photo with socks separated and review results.
- The API key belongs only on the backend. Do not embed it in an APK.
- For production Android builds, set `window.SOCKMATCH_API_BASE` to your secure HTTPS backend URL in `public/index.html` before building, and allow the app origin through `CORS_ORIGIN`.
- The app currently sends the image to the backend for AI analysis; it does not save a sock inventory.
