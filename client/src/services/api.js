/**
 * All API calls in one place.
 * Change base URL here → affects entire frontend.
 */

const API_BASE_URL = "http://localhost:3000/api";

export async function predictToolWear(imageFile) {
    const formData = new FormData();
    formData.append("file", imageFile);

    const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        body: formData,
    });

    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || "Prediction failed");
    }

    return response.json();
}
