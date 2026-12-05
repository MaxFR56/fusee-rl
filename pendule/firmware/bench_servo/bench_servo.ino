// Benchmark du servo ST3025 (ID 1, 1 Mbit/s, RX=GPIO41, TX=GPIO42, adaptateur Waveshare en mode A).
// Attend "GO\n" sur l'USB, puis : centrage lent à 180°, échelons ±5°, ±20°, ±45°, ±90° (aller-retour),
// enregistrement continu en CSV : t_us,cible,pos,vit,charge,tension_dV,temp,courant
#include <Arduino.h>
const uint8_t ID = 1; const int RXP = 41, TXP = 42;
int CENTRE = 2048;                             // remplacé par le milieu des limites EEPROM (9-12)

void envoyer(uint8_t instr, const uint8_t *p, uint8_t np) {
  uint8_t len = np + 2, s = ID + len + instr;
  while (Serial1.available()) Serial1.read();
  uint8_t b[32] = {0xFF, 0xFF, ID, len, instr}; int k = 5;
  for (int i = 0; i < np; i++) { b[k++] = p[i]; s += p[i]; }
  b[k++] = ~s; Serial1.write(b, k); Serial1.flush();
}
int lire(uint8_t *out, int n, uint32_t to_us = 3000) {
  uint8_t b[48]; int k = 0; uint32_t t0 = micros();
  while (micros() - t0 < to_us && k < 48) {
    if (Serial1.available()) b[k++] = Serial1.read();
    if (k >= 6 + n && b[0] == 0xFF) break;
  }
  for (int i = 0; i + 5 + n < k; i++)
    if (b[i] == 0xFF && b[i+1] == 0xFF && b[i+2] == ID && b[i+3] == n + 2) {
      uint8_t s = b[i+2] + b[i+3] + b[i+4];
      for (int j = 0; j < n; j++) { out[j] = b[i+5+j]; s += out[j]; }
      if ((uint8_t)~s == b[i+5+n]) return 0;
    }
  return -1;
}
void ecrire(uint8_t adr, const uint8_t *d, uint8_t n) {
  uint8_t p[16]; p[0] = adr; memcpy(p + 1, d, n); envoyer(0x03, p, n + 1); uint8_t x; lire(&x, 0);
}
void viser(int pos, int vitesse, int acc) {   // 41 acc, 42-43 position, 44-45 temps, 46-47 vitesse
  uint8_t d[7] = {(uint8_t)acc, (uint8_t)(pos & 0xFF), (uint8_t)(pos >> 8), 0, 0, (uint8_t)(vitesse & 0xFF), (uint8_t)(vitesse >> 8)};
  ecrire(41, d, 7);
}
int gCible = 2048; int gAmpMax = 0;
void echantillon() {
  uint8_t p[2] = {56, 15}, r[15]; envoyer(0x02, p, 2);
  if (lire(r, 15) < 0) return;
  int pos = r[0] | (r[1] << 8);
  int vit = r[2] | ((r[3] & 0x7F) << 8); if (r[3] & 0x80) vit = -vit;
  int chg = r[4] | ((r[5] & 0x03) << 8); if (r[5] & 0x04) chg = -chg;
  int cur = r[13] | (r[14] << 8);
  Serial.printf("%lu,%d,%d,%d,%d,%d,%d,%d\n", micros(), gCible, pos, vit, chg, r[6], r[7], cur);
}
void tenir(uint32_t ms) { uint32_t t = millis(); while (millis() - t < ms) echantillon(); }

void setup() {
  Serial.begin(115200);
  Serial1.begin(1000000, SERIAL_8N1, RXP, TXP);
}
void loop() {
  if (!Serial.available()) { delay(10); return; }
  String c = Serial.readStringUntil('\n'); c.trim();
  if (c != "GO") return;
  Serial.println("#debut");
  Serial.println("t_us,cible,pos,vit,charge,tension_dV,temp,courant");
  uint8_t q[2] = {9, 4}, l[4]; envoyer(0x02, q, 2);
  if (lire(l, 4) == 0) { int mn = l[0] | (l[1] << 8), mx = l[2] | (l[3] << 8); CENTRE = (mn + mx) / 2;
    Serial.printf("#limites %d %d centre %d\n", mn, mx, CENTRE);
    gAmpMax = (mx - mn) / 2 - 10; }
  uint8_t un = 1; ecrire(40, &un, 1);                 // couple activé
  gCible = CENTRE; viser(CENTRE, 800, 20); tenir(3000); // centrage lent (800 pas/s)
  const int AMP[4] = {57, 228, 512, 1024};            // 5°, 20°, 45°, 90°
  for (int a : AMP) for (int sgn : {1, -1}) {
    if (a > gAmpMax) { Serial.printf("#saute %d (hors limites)\n", a); continue; }
    gCible = CENTRE + sgn * a; viser(gCible, 0, 0); tenir(1500);   // vitesse et accélération max
    gCible = CENTRE;           viser(gCible, 0, 0); tenir(1500);
  }
  Serial.println("#fin");
}
