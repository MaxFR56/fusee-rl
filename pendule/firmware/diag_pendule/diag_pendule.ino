// Diagnostic du câblage de l'ESP32 du pendule, 12 V coupé (13/11/2026).
// Chaque broche est lue avec le tirage interne vers le haut, puis vers le bas :
//   1/0 = broche en l'air (rien de branché) ; 0/0 = reliée à quelque chose qui tire vers 0 V
//   (carte non alimentée, pont diviseur) ; 1/1 = tirée vers 3V3 par une résistance externe (codeur).
// GPIO1 : lecture analogique en plus (FZ0430). À la fin, GPIO47 (TRIG hacheur) et GPIO21 (DShot) restent à 0.
const int P[] = {39, 40, 21, 42, 41, 47, 1};
const char *N[] = {"codeur A", "codeur B", "DShot", "servo TX", "servo RX", "TRIG hacheur", "FZ0430 S"};
void setup() {
  Serial.begin(115200); Serial.setTxTimeoutMs(0);
  pinMode(47, OUTPUT); digitalWrite(47, LOW);
}
void loop() {
  for (int i = 0; i < 7; i++) {
    int p = P[i];
    if (p == 47) { pinMode(p, INPUT_PULLUP); delay(5); int h = digitalRead(p); pinMode(p, INPUT_PULLDOWN); delay(5); int l = digitalRead(p);
                   pinMode(p, OUTPUT); digitalWrite(p, LOW); Serial.printf("%d,%s,%d,%d\n", p, N[i], h, l); continue; }
    pinMode(p, INPUT_PULLUP); delay(5); int h = digitalRead(p);
    pinMode(p, INPUT_PULLDOWN); delay(5); int l = digitalRead(p);
    Serial.printf("%d,%s,%d,%d", p, N[i], h, l);
    if (p == 1) { pinMode(p, INPUT); delay(5); Serial.printf(",%d mV", analogReadMilliVolts(p)); }
    Serial.println();
  }
  pinMode(21, OUTPUT); digitalWrite(21, LOW);
  Serial.println("--");
  delay(1000);
}
