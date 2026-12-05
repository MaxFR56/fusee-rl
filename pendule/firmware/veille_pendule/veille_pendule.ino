// Firmware de veille du pendule pour les mises sous tension d'essai (13/11/2026).
// GPIO47 (TRIG hacheur) et GPIO21 (DShot) tenus à 0 en permanence : hacheur ouvert, aucun signal à l'ESC (il n'arme pas).
// Sortie 10 Hz : pas du codeur (PCNT x4, A=39 B=40), A, B, tension FZ0430 sur GPIO3 (mV, câblé comme au banc) et bus estimé (V = 5,042 Vpin + 0,074, étalonnage banc 01/11).
#include "driver/pulse_cnt.h"
pcnt_unit_handle_t u = NULL;
void setup() {
  pinMode(47, OUTPUT); digitalWrite(47, LOW);
  pinMode(21, OUTPUT); digitalWrite(21, LOW);
  Serial.begin(115200); Serial.setTxTimeoutMs(0);
  pinMode(39, INPUT_PULLUP); pinMode(40, INPUT_PULLUP);
  pcnt_unit_config_t cu = {}; cu.low_limit = -30000; cu.high_limit = 30000; pcnt_new_unit(&cu, &u);
  pcnt_glitch_filter_config_t fc = {}; fc.max_glitch_ns = 1000; pcnt_unit_set_glitch_filter(u, &fc);
  pcnt_chan_config_t ca = {}; ca.edge_gpio_num = 39; ca.level_gpio_num = 40;
  pcnt_chan_config_t cb = {}; cb.edge_gpio_num = 40; cb.level_gpio_num = 39;
  pcnt_channel_handle_t a, b; pcnt_new_channel(u, &ca, &a); pcnt_new_channel(u, &cb, &b);
  pcnt_channel_set_edge_action(a, PCNT_CHANNEL_EDGE_ACTION_DECREASE, PCNT_CHANNEL_EDGE_ACTION_INCREASE);
  pcnt_channel_set_level_action(a, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
  pcnt_channel_set_edge_action(b, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_DECREASE);
  pcnt_channel_set_level_action(b, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
  pcnt_unit_enable(u); pcnt_unit_clear_count(u); pcnt_unit_start(u);
  pinMode(3, INPUT_PULLUP); delay(5); int h = digitalRead(3); pinMode(3, INPUT_PULLDOWN); delay(5); int l = digitalRead(3); pinMode(3, INPUT);
  delay(1500); Serial.printf("#test GPIO3 tirage haut/bas = %d/%d (0/0 = FZ0430 et masse branches)\n", h, l);
  analogSetPinAttenuation(3, ADC_11db);
}
void loop() {
  static uint32_t t = 0;
  if (millis() - t >= 100) {
    t = millis();
    int c = 0; pcnt_unit_get_count(u, &c);
    long s = 0; for (int i = 0; i < 16; i++) s += analogReadMilliVolts(3);
    float mv = s / 16.0;
    Serial.printf("pas=%d A=%d B=%d fz_mV=%.0f bus_V=%.2f\n", c, digitalRead(39), digitalRead(40), mv, mv > 20 ? 5.042f * mv / 1000 + 0.074f : 0.0f);
  }
}
