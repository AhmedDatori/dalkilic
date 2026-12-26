"""WebRTC signalling relay between Unreal Pixel Streaming 2 and dashboard players.

The video itself never passes through the base station: this relay only introduces the two
peers (offer / answer / ICE candidates), after which the H.264 stream flows straight from the
Unreal GPU encoder to the browser. Protocol: Epic's Pixel Streaming signalling messages.

    Unreal  -> ws://127.0.0.1:8765/ps/streamer
    browser -> ws://127.0.0.1:8765/ps/player
"""
import asyncio
import itertools
import json
import os
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()
CONFIG = dict(type='config', peerConnectionOptions=dict(iceServers=[]))
TRACE = os.environ.get('EQ_SIGNAL_LOG') == '1'
PREFERRED, IDLE = 'Editor', 'DefaultStreamer'


def trace(*parts):
    if TRACE:
        print(time.strftime('%H:%M:%S'), 'signalling', *(str(p)[:140] for p in parts), flush=True)


class Relay:
    def __init__(self):
        self.streamers = {}            # streamer id -> socket
        self.players = {}              # player id -> (socket, subscribed streamer id | None)
        self._ids = itertools.count(1)
        self.connected_at = None

    def ids(self):
        """Streamer ids, the editor viewport first. With a signalling URL set Unreal also registers an
        empty 'DefaultStreamer' (the game streamer, which has no viewport in the editor): never offer it."""
        return sorted((sid for sid in self.streamers if sid != IDLE), key=lambda sid: (sid != PREFERRED, sid))

    def status(self):
        return dict(streamers=self.ids(), players=len(self.players), live=bool(self.ids()), since=self.connected_at)

    async def send(self, sock, message):
        try:
            await sock.send_text(json.dumps(message))
        except (RuntimeError, WebSocketDisconnect, ConnectionError):
            pass

    async def streamer(self, sock: WebSocket):
        await sock.accept()
        await self.send(sock, CONFIG)
        await self.send(sock, dict(type='identify'))
        sid = None
        try:
            while True:
                message = json.loads(await sock.receive_text())
                kind = message.get('type')
                trace('streamer ->', kind, message.get('playerId', ''))
                if kind == 'endpointId':
                    sid = str(message.get('id') or 'Editor')
                    self.streamers[sid] = sock
                    self.connected_at = time.time()
                    await self.send(sock, dict(type='endpointIdConfirm', committedId=sid))
                    for psock, _ in list(self.players.values()):
                        await self.send(psock, dict(type='streamerList', ids=self.ids()))
                elif kind == 'ping':
                    await self.send(sock, dict(type='pong', time=message.get('time')))
                elif kind == 'disconnectPlayer':
                    entry = self.players.get(str(message.get('playerId')))
                    if entry:
                        await entry[0].close()
                elif 'playerId' in message:
                    entry = self.players.get(str(message.pop('playerId')))
                    if entry:
                        await self.send(entry[0], message)
        except (WebSocketDisconnect, RuntimeError, ValueError) as error:
            trace('streamer closed', sid, type(error).__name__, error)
        finally:
            if sid and self.streamers.get(sid) is sock:
                del self.streamers[sid]
                for pid, (psock, subscribed) in list(self.players.items()):
                    if subscribed == sid:
                        self.players[pid] = (psock, None)
                        await self.send(psock, dict(type='streamerDisconnected'))

    async def player(self, sock: WebSocket):
        await sock.accept()
        pid = str(next(self._ids))
        self.players[pid] = (sock, None)
        await self.send(sock, CONFIG)
        try:
            while True:
                message = json.loads(await sock.receive_text())
                kind = message.get('type')
                subscribed = self.players[pid][1]
                trace('player', pid, '->', kind)
                if kind == 'listStreamers':
                    await self.send(sock, dict(type='streamerList', ids=self.ids()))
                elif kind == 'subscribe':
                    sid = str(message.get('streamerId') or '')
                    if (sid not in self.streamers or sid == IDLE) and self.ids():
                        sid = self.ids()[0]
                    if sid in self.streamers:
                        if subscribed and subscribed in self.streamers:
                            await self.send(self.streamers[subscribed], dict(type='playerDisconnected', playerId=pid))
                        self.players[pid] = (sock, sid)
                        await self.send(self.streamers[sid], dict(type='playerConnected', playerId=pid, dataChannel=True,
                                                                  sfu=False, sendOffer=True))
                elif kind == 'unsubscribe':
                    if subscribed in self.streamers:
                        await self.send(self.streamers[subscribed], dict(type='playerDisconnected', playerId=pid))
                    self.players[pid] = (sock, None)
                elif kind == 'ping':
                    await self.send(sock, dict(type='pong', time=message.get('time')))
                elif subscribed in self.streamers:      # answer, iceCandidate, layerPreference, …
                    await self.send(self.streamers[subscribed], dict(message, playerId=pid))
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass
        finally:
            _, subscribed = self.players.pop(pid, (None, None))
            if subscribed in self.streamers:
                await self.send(self.streamers[subscribed], dict(type='playerDisconnected', playerId=pid))


relay = Relay()


@router.websocket('/ps/streamer')
async def streamer(sock: WebSocket):
    await relay.streamer(sock)


@router.websocket('/ps/player')
async def player(sock: WebSocket):
    await relay.player(sock)
