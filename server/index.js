const express = require("express");
const cors = require("cors");
const helmet = require("helmet");
const predictRouter = require("./routes/predict");

const app = express();
const PORT = 3000;

// Security and CSP management
app.use(helmet({
  contentSecurityPolicy: {
    directives: {
      "default-src": ["'self'"],
      "connect-src": ["'self'", "http://localhost:8000", "http://localhost:3000", "ws://localhost:5173"],
      "script-src": ["'self'", "'unsafe-inline'", "'unsafe-eval'"],
      "style-src": ["'self'", "'unsafe-inline'"],
      "img-src": ["'self'", "data:", "blob:"],
    },
  },
}));

app.use(cors());
app.use(express.json());
app.use("/api", predictRouter);

app.get("/health", (req, res) => {
  res.json({ status: "Express server running", port: PORT });
});

app.listen(PORT, () => {
  console.log(`Express server running on http://localhost:${PORT}`);
});
