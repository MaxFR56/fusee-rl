#!/usr/bin/env python3
"""Serveur de la RD6012W (module Wi-Fi d'origine, sans flasher).

La RD6012W se connecte d'elle-même au PC (port 8080) et transporte du Modbus RTU brut sur TCP.
Ce serveur garde cette connexion et ouvre un port de commande local (127.0.0.1:8081, une
commande JSON par ligne) utilisé par le script `rd`.

Registres (Baldanos/rd6006, registers.md) : 0 modèle, 3 firmware, 8 V réglée, 9 I réglée,
10 V sortie, 11 I sortie, 12-13 P sortie, 14 V entrée, 16 protection (1 OVP, 2 OCP),
17 mode (0 CV, 1 CC), 18 sortie ON/OFF, 82 OVP, 83 OCP (mémoire M0, active).
"""
import asyncio
import json
import struct
import sys
import time

PORT_PSU = 8080
PORT_CMD = 8081
UNIT = 1
V_MAX = 13.0          # garde-fou : jamais plus sans --force (servo <= 12,6 V, ESC 3-6S)
I_MAX = 12.0


def crc16(data: bytes) -> bytes:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return struct.pack('<H', crc)


class Alim:
    def __init__(self):
        self.reader = None
        self.writer = None
        self.lock = asyncio.Lock()
        self.vs = 100.0       # échelle tension
        self.cs = 100.0       # échelle courant
        self.ps = 100.0       # échelle puissance
        self.modele = None
        self.depuis = None

    @property
    def connectee(self):
        return self.writer is not None and not self.writer.is_closing()

    async def _transaction(self, req: bytes, n_resp: int) -> bytes:
        if not self.connectee:
            raise RuntimeError("RD6012W non connectée (attendre qu'elle se connecte au port 8080)")
        async with self.lock:
            # vider ce qui traînerait
            try:
                while True:
                    await asyncio.wait_for(self.reader.read(256), 0.001)
            except (asyncio.TimeoutError, Exception):
                pass
            self.writer.write(req + crc16(req))
            await self.writer.drain()
            resp = b''
            t0 = time.monotonic()
            while len(resp) < n_resp:
                left = 2.0 - (time.monotonic() - t0)
                if left <= 0:
                    self.writer.close()
                    self.writer = None
                    raise TimeoutError("pas de réponse de la RD6012W (éteinte ou Wi-Fi coupé ?) : attendre qu'elle se reconnecte")
                chunk = await asyncio.wait_for(self.reader.read(256), left)
                if not chunk:
                    self.writer = None
                    raise RuntimeError("connexion perdue")
                resp += chunk
                if len(resp) >= 5 and resp[1] & 0x80:
                    raise RuntimeError(f"erreur Modbus {resp[2]}")
            resp = resp[:n_resp]
            if crc16(resp[:-2]) != resp[-2:]:
                raise RuntimeError("CRC faux")
            return resp

    async def lire(self, adr: int, n: int):
        r = await self._transaction(struct.pack('>BBHH', UNIT, 3, adr, n), 5 + 2 * n)
        return list(struct.unpack('>%dH' % n, r[3:3 + 2 * n]))

    async def ecrire(self, adr: int, val: int):
        await self._transaction(struct.pack('>BBHH', UNIT, 6, adr, val), 8)

    async def identifier(self):
        m = (await self.lire(0, 1))[0]
        self.modele = m
        if m // 10 == 6012 and m % 10 >= 5:        # RD6012P : échelles plus fines
            self.vs, self.cs, self.ps = 1000.0, 1000.0, 1000.0
        elif m // 10 == 6006:
            self.cs = 1000.0
        return m

    async def etat(self):
        r = await self.lire(0, 21)
        o = await self.lire(82, 2)
        return {
            'modele': r[0], 'firmware': r[3] / 100, 'temp_C': (-1 if r[4] else 1) * r[5],
            'V_reglee': r[8] / self.vs, 'I_reglee': r[9] / self.cs,
            'V': r[10] / self.vs, 'I': r[11] / self.cs, 'P': ((r[12] << 16) | r[13]) / self.ps,
            'V_entree': r[14] / 100, 'protection': {0: 'aucune', 1: 'OVP', 2: 'OCP'}.get(r[16], r[16]),
            'mode': 'CC' if r[17] else 'CV', 'sortie': bool(r[18]),
            'OVP': o[0] / self.vs, 'OCP': o[1] / self.cs,
        }


ALIM = Alim()


async def psu_conn(reader, writer):
    """Nouvelle connexion : elle ne remplace l'alimentation en place que si elle répond en Modbus."""
    peer = writer.get_extra_info('peername')
    essai = Alim()
    essai.reader, essai.writer = reader, writer
    try:
        m = await asyncio.wait_for(essai.identifier(), 3.0)
    except Exception as e:
        print(f"{time.strftime('%H:%M:%S')} connexion de {peer} ignorée (pas une RD60xx : {e})", flush=True)
        writer.close()
        return
    if ALIM.connectee:
        ALIM.writer.close()
    ALIM.reader, ALIM.writer, ALIM.depuis = reader, writer, time.time()
    ALIM.modele, ALIM.vs, ALIM.cs, ALIM.ps = m, essai.vs, essai.cs, essai.ps
    print(f"{time.strftime('%H:%M:%S')} RD6012W connectée depuis {peer}, modèle {m}", flush=True)


async def commande(c: dict):
    a = c.get('cmd')
    force = c.get('force', False)
    if a == 'etat':
        return await ALIM.etat()
    if a == 'tension':
        v = float(c['val'])
        if v > V_MAX and not force:
            raise ValueError(f"{v} V > {V_MAX} V : refusé (ajouter --force)")
        await ALIM.ecrire(8, round(v * ALIM.vs))
    elif a == 'courant':
        i = float(c['val'])
        if not 0 <= i <= I_MAX:
            raise ValueError("courant hors 0-12 A")
        await ALIM.ecrire(9, round(i * ALIM.cs))
    elif a == 'ovp':
        await ALIM.ecrire(82, round(float(c['val']) * ALIM.vs))
    elif a == 'ocp':
        await ALIM.ecrire(83, round(float(c['val']) * ALIM.cs))
    elif a == 'on':
        e = await ALIM.etat()
        if e['V_reglee'] > V_MAX and not force:
            raise ValueError(f"tension réglée {e['V_reglee']} V > {V_MAX} V : sortie non activée")
        await ALIM.ecrire(18, 1)
    elif a == 'off':
        await ALIM.ecrire(18, 0)
    elif a == 'ping':
        return {'connectee': ALIM.connectee, 'modele': ALIM.modele, 'depuis': ALIM.depuis}
    else:
        raise ValueError(f"commande inconnue : {a}")
    return await ALIM.etat()


async def cmd_conn(reader, writer):
    try:
        while line := await reader.readline():
            try:
                rep = {'ok': True, 'res': await commande(json.loads(line))}
            except Exception as e:
                rep = {'ok': False, 'erreur': str(e)}
            writer.write((json.dumps(rep) + '\n').encode())
            await writer.drain()
    finally:
        writer.close()


async def main():
    s1 = await asyncio.start_server(psu_conn, '0.0.0.0', PORT_PSU)
    s2 = await asyncio.start_server(cmd_conn, '127.0.0.1', PORT_CMD)
    print(f"En attente de la RD6012W sur le port {PORT_PSU} ; commandes sur 127.0.0.1:{PORT_CMD}", flush=True)
    async with s1, s2:
        await asyncio.gather(s1.serve_forever(), s2.serve_forever())


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
