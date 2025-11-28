const videoFeed = document.getElementById("videoFeed");
const statusBox = document.getElementById("status");
const sfrBox = document.getElementById("sfrValue");
const timerBox = document.getElementById("timer");

const ws = new WebSocket("ws://localhost:8000");

ws.onmessage = (event) => {

    const data = JSON.parse(event.data);

    // Update video feed
    videoFeed.src = "data:image/jpeg;base64," + data.frame;

    // Update status
    statusBox.innerText = data.status;

    // Update SFR
    sfrBox.innerText = data.sfr;

    // Update timer
    timerBox.innerText = data.timer + "s";
};

ws.onopen = () => statusBox.innerText = "Connected";
ws.onerror = () => statusBox.innerText = "Connection Error!";
ws.onclose = () => statusBox.innerText = "Disconnected";
