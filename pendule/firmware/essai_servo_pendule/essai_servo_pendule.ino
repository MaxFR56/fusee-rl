// Copie pour le pendule (13/11/2026) : identique au banc, + GPIO47 (hacheur) et GPIO21 (DShot) tenus à 0.
// Outil de commande du ST3025 par lignes de texte (USB) :
//   R adr n | W8 adr v | W16 adr v | EE8 adr v | EE16 adr v (EEPROM : déverrouille/reverrouille)
//   POS | GOTO pos vitesse | ETAT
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



// Essais du servo sur le pendule (13/11/2026) : SUIVI pos vitesse acc duree_ms -> couple ON, consigne, échantillons ~2 ms :
//   #S,t_us,pos,vitesse,charge,courant_mA,tension_dV,bouge   (vitesse en pas/s signée, charge en 0,1 % signée, courant signé)
//   TL x : limite de couple RAM (adresse 48, 0-1000) | OFF : couple coupé
int s16(int v, int bit) { return (v & (1 << bit)) ? -(v & ((1 << bit) - 1)) : v; }
void suivi(int pos, int vit, int acc, int duree) {
  ecrire8(40, 1); viser(pos, vit, acc);
  uint32_t t0 = micros();
  while (micros() - t0 < (uint32_t)duree * 1000) {
    uint8_t p[2] = {56, 15}, r[15]; envoyer(0x02, p, 2);
    if (lire(r, 15) == 0) {
      int ps = r[0] | (r[1] << 8), v = s16(r[2] | (r[3] << 8), 15), ch = s16(r[4] | (r[5] << 8), 10);
      int cur = s16(r[13] | (r[14] << 8), 15);
      Serial.printf("#S,%lu,%d,%d,%d,%d,%d,%d\n", micros() - t0, ps, v, ch, (int)(cur * 6.5), r[6], r[10]);
    }
    delayMicroseconds(1500);
  }
  Serial.println("#FIN");
}
void setup() { pinMode(47, OUTPUT); digitalWrite(47, LOW); pinMode(21, OUTPUT); digitalWrite(21, LOW);  // pendule : hacheur ouvert, ESC sans signal
  Serial.begin(115200); Serial1.begin(1000000, SERIAL_8N1, RXP, TXP); }
void loop() {
  if (!Serial.available()) { delay(5); return; }
  String c = Serial.readStringUntil('\n'); c.trim();
  char cmd[8] = {0}; int a = 0, b = 0; sscanf(c.c_str(), "%7s %d %d", cmd, &a, &b);
  String k(cmd);
  if (k == "R") { uint8_t p[2] = {(uint8_t)a, (uint8_t)b}, r[32]; envoyer(0x02, p, 2);
    if (lire(r, b) < 0) { Serial.println("ERR"); return; }
    Serial.print("OK"); for (int i = 0; i < b; i++) Serial.printf(" %d", r[i]); Serial.println(); }
  else if (k == "W8") { ecrire8(a, b); Serial.println("OK"); }
  else if (k == "W16") { ecrire16(a, b); Serial.println("OK"); }
  else if (k == "EE8") { ecrire8(55, 0); ecrire8(a, b); ecrire8(55, 1); Serial.println("OK"); }
  else if (k == "EE16") { ecrire8(55, 0); ecrire16(a, b); ecrire8(55, 1); Serial.println("OK"); }
  else if (k == "POS") Serial.printf("OK %d\n", lirePos());
  else if (k == "GOTO") { ecrire8(40, 1); viser(a, b, 20); Serial.println("OK"); }
  else if (k == "SUIVI") { int c2 = 0, d = 0; sscanf(c.c_str(), "%*s %d %d %d %d", &a, &b, &c2, &d); suivi(a, b, c2, d); }
  else if (k == "TL") { ecrire16(48, a); Serial.println("OK"); }
  else if (k == "OFF") { ecrire8(40, 0); Serial.println("OK"); }
  else Serial.println("ERR commande");
}
