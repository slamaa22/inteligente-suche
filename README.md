<img src="assets/icon.svg" width="64" height="64" alt="">

# Inteligente Suche

Simple Test- und Demo-Webapp für eine intelligente Produktsuche (direkte Treffer + semantische Satzsuche über die Hugging Face Inference API).

## Einrichtung & Start

1. `.env.example` nach `.env` kopieren und deinen Hugging Face Token eintragen:
   ```bash
   cp .env.example .env
   # HF_API_KEY=hf_...
   ```
   *(Alternativ kannst du den Key auch direkt in der Demo-Oberfläche oben rechts einfügen.)*

2. Server starten (benötigt Node.js >= 20, keine externen npm-Pakete nötig):
   ```bash
   npm start
   ```

3. Im Browser öffnen: `http://localhost:3000`
