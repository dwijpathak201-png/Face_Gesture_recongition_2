import base64
import asyncio
import websockets
import cv2

async def stream(websocket):
    cap = cv2.VideoCapture(0)

    while True:
        _, frame = cap.read()
        _, buffer = cv2.imencode('.jpg', frame)
        frame_b64 = base64.b64encode(buffer).decode('utf-8')

        await websocket.send(frame_b64)
        await asyncio.sleep(0.03)

async def main():
    async with websockets.serve(stream, "0.0.0.0", 8000):
        await asyncio.Future()

asyncio.run(main())