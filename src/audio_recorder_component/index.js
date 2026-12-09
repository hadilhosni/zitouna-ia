export default function ({ parentElement, setStateValue }) {
  const button = parentElement.querySelector("#record");
  const status = parentElement.querySelector("#status");
  let audioContext;
  let source;
  let processor;
  let silentGain;
  let stream;
  let chunks = [];
  let disposed = false;
  let recording = false;

  function encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeText = (offset, text) => {
      for (let i = 0; i < text.length; i++) {
        view.setUint8(offset + i, text.charCodeAt(i));
      }
    };
    writeText(0, "RIFF");
    view.setUint32(4, buffer.byteLength - 8, true);
    writeText(8, "WAVE");
    writeText(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeText(36, "data");
    view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const sample = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    }
    return buffer;
  }

  function toBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = "";
    const blockSize = 0x8000;
    for (let offset = 0; offset < bytes.length; offset += blockSize) {
      binary += String.fromCharCode(...bytes.subarray(offset, offset + blockSize));
    }
    return btoa(binary);
  }

  function resample(samples, inputRate, outputRate) {
    if (inputRate === outputRate) return samples;
    const outputLength = Math.floor(samples.length * outputRate / inputRate);
    const output = new Float32Array(outputLength);
    const ratio = inputRate / outputRate;
    for (let i = 0; i < outputLength; i++) {
      const position = i * ratio;
      const left = Math.floor(position);
      const right = Math.min(left + 1, samples.length - 1);
      const fraction = position - left;
      output[i] = samples[left] * (1 - fraction) + samples[right] * fraction;
    }
    return output;
  }

  function releaseMicrophone() {
    if (processor) processor.disconnect();
    if (source) source.disconnect();
    if (silentGain) silentGain.disconnect();
    processor = undefined;
    source = undefined;
    silentGain = undefined;
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = undefined;
    if (audioContext && audioContext.state !== "closed") {
      void audioContext.close();
    }
    audioContext = undefined;
  }

  async function finishRecording() {
    recording = false;
    button.disabled = true;
    status.textContent = "يحضّر التسجيل...";
    try {
      const inputRate = audioContext.sampleRate;
      releaseMicrophone();
      const totalSamples = chunks.reduce((total, chunk) => total + chunk.length, 0);
      if (totalSamples === 0) throw new Error("No audio samples were captured.");
      const samples = new Float32Array(totalSamples);
      let offset = 0;
      for (const chunk of chunks) {
        samples.set(chunk, offset);
        offset += chunk.length;
      }
      const wav = encodeWav(resample(samples, inputRate, 16000), 16000);
      if (disposed) return;
      setStateValue("payload", toBase64(wav));
      status.textContent = "التسجيل واجد ✅";
      button.textContent = "🎙️ عاود سجّل";
    } catch (error) {
      releaseMicrophone();
      if (!disposed) {
        status.textContent = "ما نجّمش نحضّر التسجيل. عاود سجّل أو اكتب سؤالك.";
        console.error("Could not prepare microphone recording:", error);
      }
    } finally {
      chunks = [];
      if (!disposed) button.disabled = false;
    }
  }

  async function startRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      status.textContent = "الميكروفون موش متاح في المتصفح هذا.";
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) throw new Error("Audio recording is not supported.");
      audioContext = new AudioContextClass({ sampleRate: 16000 });
      await audioContext.resume();
      source = audioContext.createMediaStreamSource(stream);
      processor = audioContext.createScriptProcessor(4096, 1, 1);
      silentGain = audioContext.createGain();
      silentGain.gain.value = 0;
      chunks = [];
      processor.onaudioprocess = event => {
        if (recording) chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
      };
      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioContext.destination);
      recording = true;
      button.textContent = "⏹️ وقّف التسجيل";
      status.textContent = "يسجّل...";
    } catch (error) {
      releaseMicrophone();
      status.textContent = error.name === "NotAllowedError"
        ? "اسمح للمتصفح باستعمال الميكروفون، وبعد عاود جرّب."
        : "ما نجّمش نشغّل الميكروفون. تثبّت من الإعدادات وعاود جرّب.";
      console.error("Could not start microphone recording:", error);
    }
  }

  function handleClick() {
    if (recording) {
      void finishRecording();
    } else {
      void startRecording();
    }
  }

  button.addEventListener("click", handleClick);
  return () => {
    disposed = true;
    button.removeEventListener("click", handleClick);
    recording = false;
    releaseMicrophone();
  };
}
