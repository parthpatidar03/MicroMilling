const express = require("express");
const multer = require("multer");
const axios = require("axios");
const FormData = require("form-data");
const fs = require("fs");
const path = require("path");

const router = express.Router();
const upload = multer({
    dest: "uploads/",
    limits: { fileSize: 5 * 1024 * 1024 }
});

const ML_API_URL = "http://localhost:8000";

router.post("/predict", (req, res, next) => {
    upload.single("file")(req, res, (err) => {
        if (err instanceof multer.MulterError && err.code === 'LIMIT_FILE_SIZE') {
            return res.status(413).json({ error: "File too large. Maximum size is 5MB." });
        } else if (err) {
            return res.status(400).json({ error: err.message });
        }
        next();
    });
}, async (req, res) => {
    if (!req.file) {
        return res.status(400).json({ error: "No file uploaded" });
    }

    try {
        const form = new FormData();
        form.append("file", fs.createReadStream(req.file.path), {
            filename: req.file.originalname,
            contentType: req.file.mimetype,
        });

        const response = await axios.post(`${ML_API_URL}/predict`, form, {
            headers: form.getHeaders(),
        });

        res.json(response.data);
    } catch (error) {
        const message = error.response?.data?.detail || error.message;
        res.status(500).json({ error: message });
    } finally {
        // Clean up uploaded temp file
        fs.unlink(req.file.path, () => { });
    }
});

module.exports = router;
