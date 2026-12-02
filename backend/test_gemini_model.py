from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Reply with exactly: VisionAudit AI is connected successfully."
)

print("\n========== GEMINI API TEST ==========")
print(response.text)
