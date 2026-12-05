// Mesure de la course libre du ST3025 (couple limité à 20 %, vitesse lente), puis limites d'angle
// en EEPROM à 5° avant chaque butée. Attend "GO\n". Résultats en lignes "#...".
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

int chercherButee(int but) {           // va lentement vers 'but', s'arrête quand la position ne bouge plus
  viser(but, 150, 10);                  // 150 pas/s ~ 13 °/s
  int last = lirePos(); uint32_t tStable = millis(), t0 = millis();
  while (millis() - t0 < 30000) {
    delay(20); int p = lirePos(); if (p < 0) continue;
    Serial.printf("#pos %d\n", p);
    if (abs(p - but) < 8) return p;                       // pas de butée avant la cible
    if (abs(p - last) > 2) { last = p; tStable = millis(); }
    else if (millis() - tStable > 400) return p;          // calé contre la butée
  }
  return last;
}

void setup() { Serial.begin(115200); Serial1.begin(1000000, SERIAL_8N1, RXP, TXP); }
void loop() {
  if (!Serial.available()) { delay(10); return; }
  String c = Serial.readStringUntil('\n'); c.trim(); if (c != "GO") return;
  ecrire8(55, 0);                          // déverrouille l'EEPROM
  ecrire16(9, 0); ecrire16(11, 4095);      // limites d'angle ouvertes pendant la mesure
  ecrire8(55, 1);
  ecrire16(48, 200);                       // couple max 20 %
  ecrire8(40, 1);
  int p0 = lirePos(); Serial.printf("#depart %d\n", p0);
  int bas = chercherButee(0);    Serial.printf("#butee_bas %d\n", bas);
  viser(p0, 300, 20); delay(1500);
  int haut = chercherButee(4095); Serial.printf("#butee_haut %d\n", haut);
  const int MARGE = 57;                    // 5°
  int mn = bas + MARGE, mx = haut - MARGE;
  if (bas <= 8) mn = 0; if (haut >= 4087) mx = 4095;       // pas de butée de ce côté
  int mil = (mn + mx) / 2;
  viser(p0, 300, 20); delay(2500);           // retour au point de départ (zéro utilisateur)
  ecrire16(48, 1000);                      // couple max rétabli
  ecrire8(55, 0); ecrire16(9, mn); ecrire16(11, mx); ecrire8(55, 1);
  Serial.printf("#limites %d %d milieu %d\n", mn, mx, mil);
  Serial.println("#fin");
}
