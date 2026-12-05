// Lecture seule du servo ST3025 via le Waveshare Bus Servo Adapter (A), cavalier sur A.
// Cherche le servo (2 brochages x 3 vitesses x ID 0-20), puis affiche position, tension,
// température, charge, courant toutes les 500 ms. AUCUNE commande de mouvement.
#include <Arduino.h>

const int PINS[6][2] = {{18, 17}, {17, 18}, {42, 41}, {41, 42}, {44, 43}, {43, 44}};   // {RX, TX}
const long BAUDS[3] = {1000000, 500000, 115200};
int gId = -1, gRx = -1, gTx = -1; long gBaud = 0;

int lirePaquet(uint8_t id, uint8_t *out, int n, uint32_t to_ms = 20) {
  // réponse : FF FF ID LEN ERR P1..Pn CHK ; on saute un éventuel écho
  uint32_t t0 = millis(); uint8_t b[64]; int k = 0;
  while (millis() - t0 < to_ms && k < (int)sizeof(b)) if (Serial1.available()) b[k++] = Serial1.read();
  for (int i = 0; i + 5 + n < k; i++) {
    if (b[i] == 0xFF && b[i+1] == 0xFF && b[i+2] == id && b[i+3] == n + 2) {
      uint8_t s = b[i+2] + b[i+3] + b[i+4];
      for (int j = 0; j < n; j++) { out[j] = b[i+5+j]; s += out[j]; }
      if ((uint8_t)~s == b[i+5+n]) return b[i+4];        // octet d'erreur du servo
    }
  }
  return -1;
}

void envoyer(uint8_t id, uint8_t instr, const uint8_t *p, uint8_t np) {
  uint8_t len = np + 2, s = id + len + instr;
  while (Serial1.available()) Serial1.read();
  Serial1.write(0xFF); Serial1.write(0xFF); Serial1.write(id); Serial1.write(len); Serial1.write(instr);
  for (int i = 0; i < np; i++) { Serial1.write(p[i]); s += p[i]; }
  Serial1.write((uint8_t)~s); Serial1.flush();
}

bool ping(uint8_t id) { uint8_t d; envoyer(id, 0x01, nullptr, 0); return lirePaquet(id, &d, 0) >= 0; }

int lireReg(uint8_t id, uint8_t adr, uint8_t n, uint8_t *out) {
  uint8_t p[2] = {adr, n}; envoyer(id, 0x02, p, 2); return lirePaquet(id, out, n);
}

bool chercher() {
  for (auto &pp : PINS) for (long bd : BAUDS) {
    Serial1.end(); Serial1.begin(bd, SERIAL_8N1, pp[0], pp[1]); delay(20);
    for (int id = 0; id <= 20; id++) if (ping(id)) { gId = id; gRx = pp[0]; gTx = pp[1]; gBaud = bd; return true; }
  }
  return false;
}

void setup() {
  Serial.begin(115200);
  uint32_t t = millis(); while (!Serial && millis() - t < 4000) delay(10);
  Serial.println("lecture_servo : recherche du servo (recommence toutes les 3 s tant qu'il n'est pas trouve)");
}

void loop() {
  if (gId < 0) {
    if (chercher()) { Serial.printf("TROUVE : ID=%d RX=GPIO%d TX=GPIO%d %ld bauds\n", gId, gRx, gTx, gBaud); return; }
    Serial.println("AUCUN SERVO TROUVE (essayer : RX/TX 18/17, 17/18, 42/41, 41/42, RX44/TX43 et inverse ; 1M, 500k, 115200 bauds ; ID 0-20)"); delay(3000); return;
  }
  static uint32_t tInfo = 0;
  if (millis() - tInfo > 5000) { tInfo = millis(); Serial.printf("[servo ID=%d RX=GPIO%d TX=GPIO%d %ld bauds]\n", gId, gRx, gTx, gBaud); }
  uint8_t r[16];
  // 56-57 position, 58-59 vitesse, 60-61 charge, 62 tension (0,1 V), 63 température, 69-70 courant
  if (lireReg(gId, 56, 15, r) >= 0) {
    int pos = r[0] | (r[1] << 8);
    int vit = r[2] | ((r[3] & 0x7F) << 8); if (r[3] & 0x80) vit = -vit;
    int chg = r[4] | ((r[5] & 0x03) << 8); if (r[5] & 0x04) chg = -chg;
    int cur = r[13] | (r[14] << 8);
    Serial.printf("pos=%d (%.1f deg) vit=%d charge=%d tension=%.1fV temp=%dC courant=%d\n",
                  pos, pos * 360.0 / 4096.0, vit, chg, r[6] / 10.0, r[7], cur);
  } else Serial.println("pas de reponse");
  delay(500);
}
