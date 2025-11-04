// app.js
// IMPORTANT: polyfill fetch / Headers / Request / Response BEFORE importing SDKs that rely on them
import { fetch, Headers, Request, Response } from "undici";
global.fetch = fetch;
global.Headers = Headers;
global.Request = Request;
global.Response = Response;

import express from "express";
import multer from "multer";
import fs from "fs";
import path from "path";
import dotenv from "dotenv";
import cors from "cors";
import { GoogleGenAI } from "@google/genai";

dotenv.config();

const PORT = process.env.PORT || 3000;
const UPLOAD_DIR = path.join(process.cwd(), "uploads");
if (!fs.existsSync(UPLOAD_DIR)) fs.mkdirSync(UPLOAD_DIR, { recursive: true });

const app = express();
app.use(cors());
app.use(express.json());
app.use("/uploads", express.static(UPLOAD_DIR));

// multer config
const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, UPLOAD_DIR),
  filename: (req, file, cb) => {
    const ext = path.extname(file.originalname) || "";
    cb(null, `${Date.now()}-${Math.random().toString(36).slice(2, 8)}${ext}`);
  },
});
const maxSize = parseInt(process.env.MAX_UPLOAD_SIZE_BYTES || "8000000", 10);
const upload = multer({
  storage,
  limits: { fileSize: maxSize },
  fileFilter: (req, file, cb) => {
    if (file.fieldname === "image") {
      return file.mimetype.startsWith("image/") ? cb(null, true) : cb(new Error("Image required"));
    }
    if (file.fieldname === "audio") {
      return file.mimetype.startsWith("audio/") ? cb(null, true) : cb(new Error("Audio required"));
    }
    cb(null, true);
  },
});

// require API key
if (!process.env.GEMINI_API_KEY) {
  console.error("Set GEMINI_API_KEY in .env (get it from Google AI Studio).");
  process.exit(1);
}

// Initialize Google Gen AI client
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

// helper: convert buffer to inlineData part
function makeInlinePartFromBuffer(buffer, mimeType, filename) {
  return {
    inlineData: {
      mimeType: mimeType || "application/octet-stream",
      filename: filename || "file.bin",
      data: buffer.toString("base64"),
    },
  };
}

// Endpoint: accept image + audio
app.post(
  "/api/solve",
  upload.fields([
    { name: "image", maxCount: 1 },
    { name: "audio", maxCount: 1 },
  ]),
  async (req, res) => {
    try {
      const files = req.files || {};
      if (!files.image?.[0]) return res.status(400).json({ error: "Missing image file" });
      if (!files.audio?.[0]) return res.status(400).json({ error: "Missing audio file" });

      const imageFile = files.image[0];
      const audioFile = files.audio[0];
      const farmerName = req.body.farmerName || "Farmer";

      // Build local URL for developer environment (served by this server)
      const imageUrl = `${req.protocol}://${req.get("host")}/uploads/${encodeURIComponent(imageFile.filename)}`;

      // Prepare a multimodal request to Gemini.
      const model = process.env.GEMINI_MODEL || "gemini-2.5-flash";

      // Build the prompt (explicit instructions)
      const textPrompt = `
You are an expert agricultural advisor. Use the attached image and audio to:
1) Identify crop and visible problems (disease/pest/nutrient/etc).
2) Give a probable diagnosis and confidence: low/medium/high.
3) Provide 3 immediate steps, required materials, and a 7-day follow-up checklist.
4) If image/audio are unclear, request specific follow-up photos or short voice checks.
Respond in parse json object:
{ "diagnosis": "...", "confidence": "...", "immediate_steps": [...], "materials": [...], "followup": [...], "safety": "...", "notes": "..." }
Keep answers short, actionable, and field-friendly.
`.trim();

      // Read files into buffers (sync small files; if very large, consider streaming/upload approach)
      const imageBuffer = fs.readFileSync(imageFile.path);
      const audioBuffer = fs.readFileSync(audioFile.path);

      // Build contents with parts. Each part MUST have exactly one data-like field.
      const contents = [
        {
          role: "user",
          parts: [
            { text: textPrompt }, // text part
            makeInlinePartFromBuffer(imageBuffer, imageFile.mimetype || "image/jpeg", imageFile.originalname || imageFile.filename),
            makeInlinePartFromBuffer(audioBuffer, audioFile.mimetype || "audio/wav", audioFile.originalname || audioFile.filename),
          ],
        },
      ];

      // Debug: print parts keys (avoid logging full base64)
      console.log(
        "generateContent payload preview:",
        JSON.stringify(
          {
            model,
            contents: contents.map((c) => ({
              role: c.role,
              parts: c.parts.map((p) => Object.keys(p)),
            })),
          },
          null,
          2
        )
      );

      // Send request to Gemini
      const response = await ai.models.generateContent({
        model,
        contents,
      });

      // Extract text safely from a few possible shapes
      let textOutput = "";
      if (response == null) {
        textOutput = "";
      } else if (typeof response === "string") {
        textOutput = response;
      } else if (response?.text) {
        textOutput = response.text.replace(/```json|```/g, '');
      } else if (Array.isArray(response?.outputs) && response.outputs.length > 0) {
        textOutput = response.outputs
          .map((o) => {
            if (typeof o === "string") return o;
            if (o?.content) return o.content.map((c) => c.text ?? "").join("");
            // some SDK shapes: output[0].candidates[0].content...
            if (Array.isArray(o?.candidates) && o.candidates[0]?.content) {
              return o.candidates[0].content.map((c) => c.text ?? "").join("");
            }
            return JSON.stringify(o);
          })
          .join("\n")
          .trim();
      } else {
        try {
          textOutput = JSON.stringify(response);
        } catch {
          textOutput = String(response);
        }
      }

      // Try parse JSON (we asked for JSON). If parse fails, leave structured null.
      let structured = null;
      try {
        structured = JSON.parse(textOutput);
      } catch (err) {
        structured = null;
      }

      // Return useful info to client
      res.json({
        farmerName,
        imageUrl,
        rawModelOutput: JSON.parse(textOutput),
        structuredOutput: structured,
      });
    } catch (err) {
      console.error("Error /api/solve:", err);
      // Multer file filter errors sometimes come through as plain Error instances
      if (err instanceof multer.MulterError) {
        return res.status(400).json({ error: "Upload error", details: err.message });
      }
      res.status(500).json({ error: "Server error", details: String(err) });
    }
  }
);

// Serve a simple UI if present
app.get("/", (req, res) => {
  const indexPath = path.join(process.cwd(), "public", "index.html");
  if (fs.existsSync(indexPath)) return res.sendFile(indexPath);
  res.send("<h1>Gemini multimodal server</h1><p>POST /api/solve with image (image) + audio (audio)</p>");
});

app.listen(PORT, () => {
  console.log(`Server listening on http://localhost:${PORT}`);
});
