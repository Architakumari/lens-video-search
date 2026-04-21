"""
Start the Video Search Engine.
Usage: python run.py
Then open http://localhost:8000 in your browser.
"""
import uvicorn

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  LENS — Intelligent Video Search Engine")
    print("  Open http://localhost:8000 in your browser")
    print("="*50 + "\n")
    uvicorn.run(
        "src.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
