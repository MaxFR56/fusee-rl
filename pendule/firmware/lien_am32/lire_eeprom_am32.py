#!/usr/bin/env python3
"""Lecture SEULE des réglages AM32 de l'ESC par son chargeur d'amorçage, via l'ESP32 (firmware lien_am32).
N'envoie que : init BLHeli, SET_ADDRESS (0xFF), READ_FLASH (0x03). Aucune commande d'écriture ni d'effacement.
Usage (sur le Pi) : python3 lire_eeprom_am32.py [/dev/ttyACM0]"""
import sys, time, json, serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
s = serial.Serial(PORT, 115200, timeout=2)
time.sleep(0.5); s.reset_input_buffer()

def crc16(b):
    r = 0
    for x in b:
        for _ in range(8):
            r = (r >> 1) ^ 0xA001 if (x ^ r) & 1 else r >> 1
            x >>= 1
    return r

def echange(octets):
    s.write(("X" + bytes(octets).hex().upper() + "\n").encode())
    while True:
        l = s.readline().decode(errors="replace").strip()
        if not l: raise TimeoutError("ESP32 muet")
        if l.startswith("R"): return bytes.fromhex(l[1:])

def cmd(c):
    return echange(c + [crc16(c) & 0xFF, crc16(c) >> 8])

INIT = [0] * 8 + [0x0D] + list(b"BLHeli") + [0xF4, 0x7D]
info = b""
for essai in range(5):
    info = echange(INIT)
    if len(info) >= 8 and info[:3] == b"471": break
    time.sleep(0.2)
print("deviceInfo :", info.hex(" "))
if info[:3] != b"471":
    sys.exit("pas de réponse du chargeur AM32 (ESC alimenté après le flash de lien_am32 ?)")
code = info[4]
ADR = {0x1F: 0x7C00, 0x35: 0xF800, 0x2B: 0x7E00, 0x15: None, 0x16: None}.get(code)
print(f"broche 0x{info[3]:02X}, code mémoire 0x{code:02X}, protocole {info[7] if len(info) > 7 else '?'}")

def lire(adr, n):
    a = cmd([0xFF, 0x00, adr >> 8, adr & 0xFF])
    if a[-1:] != b"\x30": raise RuntimeError(f"SET_ADDRESS refusé : {a.hex()}")
    r = cmd([0x03, n & 0xFF])
    d = r[:n]
    if len(r) < n + 3 or r[n + 2] != 0x30 or crc16(d) != (r[n] | r[n + 1] << 8):
        raise RuntimeError(f"lecture invalide ({len(r)} octets) : {r.hex()}")
    return d

if ADR is None:
    sys.exit("code mémoire non prévu : arrêt")
step = 4 if code == 0x2B else 1          # adresses décalées de 2 bits sur les 128 k
nom = lire(ADR - 32 // step, 32)
ee = b"".join(lire(ADR + k // step, 48) for k in (0, 48, 96, 144))
print("nom (EEPROM-32) :", nom)
print("EEPROM :", ee[:48].hex(" "))
CH = ["boot", "eeprom_version", "bootloader_version", "fw_major", "fw_minor", "max_ramp", "minimum_duty_cycle",
      "disable_stick_calibration", "absolute_voltage_cutoff", "current_P", "current_I", "current_D", "active_brake_power",
      "brake_on_zero_throttle", "demag_comp", "r15", "r16", "dir_reversed", "bi_direction", "use_sine_start", "comp_pwm",
      "variable_pwm", "stuck_rotor_protection", "advance_level", "pwm_frequency", "startup_power", "motor_kv", "motor_poles",
      "brake_on_stop", "stall_protection", "beep_volume", "telemetry_on_interval", "servo_low", "servo_high", "servo_neutral",
      "servo_dead_band", "low_voltage_cut_off", "low_cell_volt_cutoff", "rc_car_reverse", "use_hall_sensors",
      "sine_mode_changeover", "drag_brake_strength", "driving_brake_strength", "limit_temperature", "limit_current",
      "sine_mode_power", "input_type", "auto_advance"]
d = {k: ee[i] for i, k in enumerate(CH)}
for k, v in d.items(): print(f"  {k:28s} {v}")
out = dict(port=PORT, date=time.strftime("%Y-%m-%d %H:%M:%S"), deviceInfo=info.hex(), nom=nom.hex(),
           nom_txt=nom.decode(errors="replace"), eeprom=ee.hex(), champs=d)
json.dump(out, open(f"am32_eeprom_{time.strftime('%Y%m%d_%H%M%S')}.json", "w"), indent=1)
print("enregistré")
