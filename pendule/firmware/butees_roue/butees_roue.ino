// Trouve les DEUX butées : mode roue (rotation continue, registre 33 = 1), couple 20 %, lent.
// Sens + jusqu'au calage, puis sens - jusqu'au calage. Remet le mode position (33 = 0) à la fin.
#include <Arduino.h>
const uint8_t ID = 1; const int RXP = 41, TXP = 42;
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

int lirePos() { uint8_t p[2] = {56, 2}, r[2]; envoyer(0x02, p, 2); return lire(r, 2) < 0 ? -1 : (r[0] | (r[1] << 8)); }
void ecrire16(uint8_t adr, int v) { uint8_t d[2] = {(uint8_t)(v & 0xFF), (uint8_t)(v >> 8)}; ecrire(adr, d, 2); }
void ecrire8(uint8_t adr, uint8_t v) { ecrire(adr, &v, 1); }


void vitesse(int v) {                    // mode roue : 46-47 vitesse, bit 15 = sens négatif
  int m = abs(v) | (v < 0 ? 0x8000 : 0); ecrire16(46, m);
}
int caler(int v, const char *nom) {
  vitesse(v);
  int last = lirePos(), tour = 0; long cumul = 0; uint32_t tStable = millis(), t0 = millis();
  while (millis() - t0 < 40000) {
    delay(20); int p = lirePos(); if (p < 0) continue;
    int d = p - last; if (d > 2048) d -= 4096; if (d < -2048) d += 4096;   // passage 4095 <-> 0
    cumul += d;
    Serial.printf("#pos %d cumul %ld\n", p, cumul);
    if (abs(d) > 2) tStable = millis();
    last = p;
    if (millis() - tStable > 500) { vitesse(0); Serial.printf("#butee_%s %d (parcours %ld pas)\n", nom, p, cumul); return p; }
    if (labs(cumul) > 4300) { vitesse(0); Serial.printf("#pas_de_butee_%s\n", nom); return -1; }
  }
  vitesse(0); return -2;
}
void setup() { Serial.begin(115200); Serial1.begin(1000000, SERIAL_8N1, RXP, TXP); }
void loop() {
  if (!Serial.available()) { delay(10); return; }
  String c = Serial.readStringUntil('\n'); c.trim(); if (c != "GO") return;
  ecrire16(48, 200); ecrire8(40, 0);
  ecrire8(55, 0); ecrire8(33, 1); ecrire8(55, 1);       // mode roue
  ecrire8(40, 1);
  Serial.printf("#depart %d\n", lirePos());
  int hp = caler(+150, "plus");  delay(500);
  int hm = caler(-150, "moins"); delay(500);
  vitesse(0); ecrire8(40, 0);
  ecrire8(55, 0); ecrire8(33, 0); ecrire8(55, 1);       // retour mode position
  ecrire16(48, 1000);
  Serial.printf("#resultat plus %d moins %d\n", hp, hm);
  Serial.println("#fin");
}
