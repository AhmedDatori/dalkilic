// Live robot video over WebRTC (Unreal Pixel Streaming). The base station relays only the
// signalling messages on /ps/player; the H.264 video flows peer-to-peer from the GPU encoder.
export type StreamState = 'connecting' | 'waiting' | 'live' | 'stalled'
export interface StreamStats { fps: number; width: number; height: number; kbps: number; jitterMs: number; dropped: number; decodeMs: number | null }

export function playStream(video: HTMLVideoElement, onState: (s: StreamState) => void, onStats: (s: StreamStats) => void) {
  let ws: WebSocket | null = null
  let pc: RTCPeerConnection | null = null
  let closed = false
  let retry: number | undefined
  let poll: number | undefined
  let last = { bytes: 0, frames: 0, decode: 0, time: 0 }

  const send = (message: object) => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(message)) }
  const dropPeer = () => { pc?.close(); pc = null; video.srcObject = null; last = { bytes: 0, frames: 0, decode: 0, time: 0 } }

  async function onOffer(sdp: string) {
    dropPeer()
    const peer = pc = new RTCPeerConnection({ iceServers: [] })
    peer.onicecandidate = e => { if (e.candidate) send({ type: 'iceCandidate', candidate: e.candidate }) }
    peer.ontrack = e => {
      if (e.track.kind !== 'video') return
      // Real-time view: play frames as they arrive instead of buffering for smoothness.
      const receiver = e.receiver as RTCRtpReceiver & { jitterBufferTarget?: number; playoutDelayHint?: number }
      receiver.jitterBufferTarget = 0; receiver.playoutDelayHint = 0
      video.srcObject = e.streams[0] ?? new MediaStream([e.track])
      video.play().catch(() => undefined)
    }
    peer.onconnectionstatechange = () => {
      if (peer !== pc) return
      if (peer.connectionState === 'failed' || peer.connectionState === 'disconnected') { dropPeer(); onState('waiting'); send({ type: 'listStreamers' }) }
    }
    await peer.setRemoteDescription({ type: 'offer', sdp })
    const answer = await peer.createAnswer()
    await peer.setLocalDescription(answer)
    send({ type: 'answer', sdp: answer.sdp })
  }

  function connect() {
    if (closed) return
    onState('connecting')
    const socket = ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ps/player`)
    socket.onmessage = async event => {
      const m = JSON.parse(typeof event.data === 'string' ? event.data : await (event.data as Blob).text())
      try {
        if (m.type === 'config') send({ type: 'listStreamers' })
        else if (m.type === 'streamerList') {
          if (m.ids?.length) { if (!pc) send({ type: 'subscribe', streamerId: m.ids[0] }) }
          else { onState('waiting'); window.setTimeout(() => send({ type: 'listStreamers' }), 1000) }
        }
        else if (m.type === 'offer') await onOffer(m.sdp)
        else if (m.type === 'iceCandidate' && pc && m.candidate) await pc.addIceCandidate(m.candidate)
        else if (m.type === 'streamerDisconnected') { dropPeer(); onState('waiting'); send({ type: 'listStreamers' }) }
      } catch (error) { console.warn('stream signalling', error) }
    }
    socket.onclose = () => { if (socket !== ws) return; dropPeer(); if (!closed) { onState('connecting'); retry = window.setTimeout(connect, 1500) } }
    socket.onerror = () => socket.close()
  }

  poll = window.setInterval(async () => {
    if (!pc) return
    const report = await pc.getStats().catch(() => null)
    report?.forEach(item => {
      if (item.type !== 'inbound-rtp' || item.kind !== 'video') return
      const now = item.timestamp as number
      if (last.time) {
        const seconds = (now - last.time) / 1000
        const frames = (item.framesDecoded ?? 0) - last.frames
        const fps = frames / seconds
        onStats({ fps: Math.round(fps), width: item.frameWidth ?? 0, height: item.frameHeight ?? 0,
          kbps: Math.round(((item.bytesReceived ?? 0) - last.bytes) * 8 / seconds / 1000), jitterMs: Math.round((item.jitter ?? 0) * 1000),
          dropped: item.framesDropped ?? 0, decodeMs: frames > 0 ? Math.round(((item.totalDecodeTime ?? 0) - last.decode) / frames * 10000) / 10 : null })
        onState(fps >= 1 ? 'live' : 'stalled')
      }
      last = { bytes: item.bytesReceived ?? 0, frames: item.framesDecoded ?? 0, decode: item.totalDecodeTime ?? 0, time: now }
    })
  }, 1000)

  connect()
  return () => { closed = true; window.clearTimeout(retry); window.clearInterval(poll); dropPeer(); ws?.close(); ws = null }
}
