# RD6012W pilotée depuis le PC (module Wi-Fi d'origine, sans flasher)

La RD6012W se connecte elle-même au PC sur le port **8080** et y transporte du Modbus RTU.
`rd_serveur.py` garde cette connexion ; `rd` envoie les commandes.

## Une seule fois

1. Pare-feu (firewalld, zone public) : `sudo firewall-cmd --zone=public --add-port=8080/tcp --permanent && sudo firewall-cmd --reload`
2. PC sur le Wi-Fi **2,4 GHz** <SSID 2,4 GHz> (le module ne voit pas le 5 GHz).
3. RD6012W : menu système, interface de communication sur **WiFi**.
4. Envoi du Wi-Fi et de l'IP du PC au module (SmartConfig) avec le script `riden_wifi_provision.py` du projet libre
   riden-mqtt-bridge (auteur DetFisch, GitHub) :
   `python3 riden_wifi_provision.py --server-ip <IP du PC> --ssid <SSID> --bssid <BSSID du routeur>`
   (mot de passe demandé au clavier).
5. Réserver l'IP du PC dans le routeur : la RD6012W se connecte toujours à la même adresse.

## À chaque séance

- `python3 rd_serveur.py &` puis attendre « RD6012W connectée ».
- `./rd etat`, `./rd tension 12`, `./rd courant 1.5`, `./rd ovp 13`, `./rd on`, `./rd off`, `./rd suivi 30 essai.csv`.
- Garde-fou : refus au-dessus de 13 V sans `--force`.
- Firmware d'origine : < 10 requêtes/s (Riden). Pour plus : firmware UniSoft (alimentation) ou riden-dongle (module, ESP-12F seulement).

Registres : Baldanos/rd6006 `registers.md`. Testé le 16/10 sur la vraie RD6012W (modèle 60121, module Wi-Fi W02). Une connexion qui ne répond pas en Modbus est ignorée.
