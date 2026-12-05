// Campagne de mesures ST3025. Une commande par ligne (USB), exécutée puis "#done" :
//   STEP amp_deg hold_ms                échelon depuis le zéro et retour (amp signé)
//   SINE amp_deg freq_hz duree_s dtcmd_ms
//   CHIRP amp_deg f0 f1 duree_s dtcmd_ms
//   RAND amp_deg hold_min_ms hold_max_ms duree_s graine
//   REV amp1_deg amp2_deg delai_ms hold_ms   échelon amp1 puis, après delai, nouvelle cible amp2 (freinage en plein mouvement)
//   STEPAT depart_deg amp_deg hold_ms   échelon amp depuis une autre position de départ
//   INFO                                 #info temp_C tension_dV statut charge
//   ZERO                                 retour lent au zéro
// Flux : t_us,cible,pos,vit,charge,tension_dV,temp,courant (cible et pos en pas bruts)
#include <Arduino.h>
const uint8_t ID = 1; const int RXP = 41, TXP = 42;
const int ZERO = 2088;
const int BORNE = 1252;                       // ±110° autour du zéro, dans les limites EEPROM 554-3563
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

int gCible = ZERO;
int borne(int p) { return constrain(p, ZERO - BORNE, ZERO + BORNE); }
void cible(int p, int v = 0, int a = 0) { gCible = borne(p); viser(gCible, v, a); }
int degPas(float d) { return (int)lroundf(d * 4096.0f / 360.0f); }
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
int gPos = -1;
int lirePosE() { uint8_t p[2] = {56, 2}, r[2]; envoyer(0x02, p, 2); return lire(r, 2) < 0 ? -1 : (r[0] | (r[1] << 8)); }
void rejoindre(uint32_t tmax_ms) {          // échantillonne jusqu'à ce que la position atteigne la cible (±2 pas), puis 200 ms
  uint32_t t = millis();
  while (millis() - t < tmax_ms) { echantillon(); int p = lirePosE(); if (p >= 0 && abs(p - gCible) <= 2) break; }
  tenir(200);
}
void setup() { Serial.begin(921600); Serial1.begin(1000000, SERIAL_8N1, RXP, TXP); }
void loop() {
  if (!Serial.available()) { delay(2); return; }
  String c = Serial.readStringUntil('\n'); c.trim();
  char k[8] = {0}; float p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
  sscanf(c.c_str(), "%7s %f %f %f %f %f", k, &p1, &p2, &p3, &p4, &p5);
  String K(k);
  uint8_t un = 1; ecrire(40, &un, 1);
  uint8_t tq[2] = {0xE8, 0x03}; ecrire(48, tq, 2);      // couple 100 %
  Serial.printf("#test %s\n", c.c_str());
  if (K == "STEP") { cible(ZERO); tenir(150); cible(ZERO + degPas(p1)); tenir((uint32_t)p2); cible(ZERO); tenir((uint32_t)p2); }
  else if (K == "SINE" || K == "CHIRP") {
    float A = degPas(p1), f0 = p2, f1 = (K == "CHIRP") ? p3 : p2, T = (K == "CHIRP") ? p4 : p3;
    uint32_t dtc = (uint32_t)((K == "CHIRP") ? p5 : p4) * 1000; if (dtc < 1000) dtc = 5000;
    cible(ZERO); tenir(200);
    uint32_t t0 = micros(), tl = 0;
    while (true) {
      float t = (micros() - t0) / 1e6f; if (t > T) break;
      if (micros() - tl >= dtc) {
        tl = micros();
        float ph = (K == "CHIRP") ? 2 * PI * (f0 * t + 0.5f * (f1 - f0) / T * t * t) : 2 * PI * f0 * t;
        cible(ZERO + (int)lroundf(A * sinf(ph)));
      }
      echantillon();
    }
    cible(ZERO); tenir(300);
  }
  else if (K == "RAND") {
    randomSeed((uint32_t)p5); int A = degPas(p1); uint32_t t0 = millis();
    while (millis() - t0 < (uint32_t)(p4 * 1000)) { cible(ZERO + random(-A, A + 1)); tenir(random((long)p2, (long)p3 + 1)); }
    cible(ZERO); tenir(400);
  }
  else if (K == "REV") { cible(ZERO); tenir(150); cible(ZERO + degPas(p1)); tenir((uint32_t)p3); cible(ZERO + degPas(p2)); tenir((uint32_t)p4); cible(ZERO); tenir((uint32_t)p4); }
  else if (K == "STEPAT") { cible(ZERO + degPas(p1), 400, 30); rejoindre(6000); cible(ZERO + degPas(p1)); tenir(100);
    cible(ZERO + degPas(p1 + p2)); tenir((uint32_t)p3); cible(ZERO + degPas(p1)); tenir((uint32_t)p3); cible(ZERO, 400, 30); rejoindre(6000); }
  else if (K == "INFO") { uint8_t q[2] = {60, 6}, r[6]; envoyer(0x02, q, 2);
    if (lire(r, 6) == 0) Serial.printf("#info %d %d %d %d\n", r[3], r[2], r[5], r[0] | ((r[1] & 3) << 8)); else Serial.println("#info -1 -1 -1 -1"); }
  else if (K == "ZERO") { cible(ZERO, 300, 20); rejoindre(15000); }
  Serial.println("#done");
}
