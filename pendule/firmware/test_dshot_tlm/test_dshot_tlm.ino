// Test : DShot300 (RMT, GPIO21) avec demande de télémétrie toutes les 30 ms ; trames KISS lues sur GPIO38.
// Série : g<pm> gaz pour mille (plafond 300), s stop ; chien de garde 0,5 s. Sortie : #T,ms,erpm,V,A,C et #stat.
#define PIN_ESC 21
#define PIN_TLM 38
const int MAX_PM = 300;
rmt_data_t trame[16];
int gaz = 0; uint32_t dernierOrdre = 0, tDem = 0, tStat = 0, octets = 0, ok = 0, bad = 0;
uint8_t tlm[10]; int tlmN = 0;
uint8_t crc8u(uint8_t c, uint8_t seed) { uint8_t u = c ^ seed; for (int i = 0; i < 8; i++) u = (u & 0x80) ? 0x07 ^ (u << 1) : (u << 1); return u; }
uint8_t crc8(const uint8_t *b, int n) { uint8_t c = 0; for (int i = 0; i < n; i++) c = crc8u(b[i], c); return c; }
void envoyer(uint16_t v, bool t) {
  uint16_t p = (v << 1) | (t ? 1 : 0);
  uint16_t crc = (p ^ (p >> 4) ^ (p >> 8)) & 0x0F;
  p = (p << 4) | crc;
  for (int i = 0; i < 16; i++) {
    bool b = p & (0x8000 >> i);                 // 10 MHz : bit 3,33 µs ; 1 = 2,5 µs haut, 0 = 1,25 µs haut
    trame[i].level0 = 1; trame[i].duration0 = b ? 25 : 12;
    trame[i].level1 = 0; trame[i].duration1 = b ? 8 : 21;
  }
  rmtWrite(PIN_ESC, trame, 16, RMT_WAIT_FOR_EVER);
}
String ligne;
void setup() {
  Serial.begin(115200);
  Serial1.begin(115200, SERIAL_8N1, PIN_TLM, -1);
  bool okr = rmtInit(PIN_ESC, RMT_TX_MODE, RMT_MEM_NUM_BLOCKS_1, 10000000);
  rmtSetEOT(PIN_ESC, LOW);
  Serial.printf("#rmt %d\n", okr);
}
void loop() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n') { ligne.trim(); dernierOrdre = millis();
      if (ligne[0] == 'g') gaz = constrain(ligne.substring(1).toInt(), 0, MAX_PM);
      else if (ligne[0] == 's') gaz = 0;
      ligne = ""; } else ligne += ch;
  }
  if (millis() - dernierOrdre > 500) gaz = 0;
  static uint32_t tEnv = 0;
  if (micros() - tEnv >= 1000) {                      // trame toutes les 1 ms
    tEnv = micros();
    bool dem = millis() - tDem >= 30;
    if (dem) tDem = millis();
    envoyer(gaz == 0 ? 0 : 48 + (uint32_t)gaz * 1999 / 1000, dem);
  }
  while (Serial1.available()) {
    uint8_t b = Serial1.read(); octets++;
    if (tlmN < 10) tlm[tlmN++] = b; else { memmove(tlm, tlm + 1, 9); tlm[9] = b; }
    if (tlmN == 10) {
      if (crc8(tlm, 9) == tlm[9]) { ok++;
        Serial.printf("#T,%lu,%lu,%.2f,%.2f,%u\n", millis(), ((tlm[7] << 8) | tlm[8]) * 100UL,
                      ((tlm[1] << 8) | tlm[2]) / 100.0, ((tlm[3] << 8) | tlm[4]) / 100.0, tlm[0]);
        tlmN = 0; } else bad++;
    }
  }
  if (millis() - tStat > 1000) { tStat = millis(); Serial.printf("#stat gaz=%d octets=%lu ok=%lu bad=%lu\n", gaz, octets, ok, bad); }
}
