# Humor-Musica — reconhecimento facial individual

Esta versão preserva o fluxo musical do projeto original e adiciona uma interface PySide6 para cadastro de perfis faciais nomeados, captura de fotografias em quatro poses, geração de embeddings ArcFace, comparação de identidade e análise emocional do rosto selecionado.

## 1. Requisitos do sistema

### Arch Linux

```bash
sudo pacman -Syu
sudo pacman -S --needed python python-pip mpv ttf-dejavu libglvnd libxkbcommon-x11 xcb-util-cursor xorg-xwayland
```

Se necessário, conceda acesso à câmera:

```bash
sudo usermod -aG video "$USER"
```

Encerre a sessão e entre novamente.

### Ubuntu

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip mpv libgl1 libglib2.0-0 libxcb-cursor0 libxkbcommon-x11-0
```

## 2. Ambiente Python

Execute na pasta raiz do projeto (onde está `app.py`):

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

No primeiro início, o sistema baixa o modelo ONNX YuNet. O DeepFace também poderá baixar os pesos do ArcFace. É necessária conexão com a internet nessa primeira execução.

## 3. Músicas

Coloque as músicas dentro da pasta `MUSICAS/` na raiz do projeto. Use uma subpasta por emoção:

```text
MUSICAS/
├── feliz/
├── triste/
├── raiva/
├── medo/
├── nojo/
├── surpresa/
└── neutro/
```

Coloque as faixas de áudio nas pastas correspondentes. Quando houver várias faixas para a emoção calculada, o programa escolhe uma delas aleatoriamente. O `mpv` precisa estar instalado e disponível no PATH.

## 4. Executar

```bash
./.venv/bin/python app.py
```

A interface possui abas para câmera/monitoramento, configurações e cadastro facial. Em Configurações, use Gerenciar perfis para selecionar ou remover perfis.

1. Abra **Configurações** e defina o nome local e a quantidade de capturas por posição.
2. Clique em **Cadastrar / substituir pessoa**.
3. Confirme que a pessoa autorizou o tratamento dos dados biométricos.
4. Durante o cadastro, somente uma pessoa pode estar visível. Siga as instruções para frontal, esquerda, direita e cima.
5. O programa só aceita um frame quando a pose estimada corresponde à etapa, a imagem tem nitidez mínima e a detecção encontrou exatamente um rosto.
6. Ao concluir, as fotografias e os embeddings são salvos em uma pasta com o nome da pessoa dentro de `dados_faciais/perfis/`.
7. Clique em **Iniciar reconhecimento**. Os outros rostos são comparados, mas somente o rosto que corresponde ao cadastro é usado na análise emocional.
8. Durante a reprodução, a identidade e a emoção são verificadas em intervalos de um segundo. Ao terminar a faixa, a próxima é escolhida pela média das emoções válidas; ela só toca se o perfil continuar presente.

Pressione o botão de parar música para interromper a faixa. Fechar a janela encerra câmera e reprodução.

## 5. Estrutura dos dados biométricos

```text
dados_faciais/perfis/NOME_DA_PESSOA/
├── cadastro.json
├── embeddings.npz
└── fotos/
    ├── frontal/
    ├── esquerda/
    ├── direita/
    └── cima/
```

As fotografias são preservadas em JPEG e os embeddings são armazenados em arquivo NumPy compactado. **Gerenciar perfis** permite selecionar a pasta ativa ou remover individualmente um perfil e seus dados.

## 6. Ajustes e limitações importantes

- O limiar de distância cosseno é um parâmetro experimental. O valor padrão `0.68` deve ser validado com a câmera, iluminação e pessoa reais. Diminuir o valor tende a reduzir falsas aceitações, mas pode aumentar rejeições.
- A estimativa de pose com cinco pontos faciais do YuNet e `solvePnP` é aproximada. Se a orientação esquerda/direita ou a inclinação para cima estiver invertida na câmera utilizada, ajuste os sinais em `reconhecimento_facial/cadastro.py`.
- A análise emocional é uma estimativa automatizada, não uma medição clínica ou objetiva do estado psicológico.
- O reconhecimento biométrico pode falhar com iluminação ruim, oclusões, mudanças grandes de aparência ou ângulos extremos. Na dúvida, o sistema deve ficar sem analisar emoções.
- O protótipo executa a identificação por intervalos e usa o resultado para selecionar a pessoa. Para uso mais rigoroso, recomenda-se adicionar teste de vivacidade (anti-spoofing), calibração do limiar com amostras negativas e confirmação de identidade em múltiplos frames antes de liberar a análise.
- As fotografias e embeddings são dados biométricos sensíveis. Cadastre apenas com consentimento explícito, restrinja o acesso ao diretório e apague os dados quando não forem mais necessários. O armazenamento local não substitui uma avaliação de conformidade com a LGPD.

## 7. Diagnóstico

**`No module named PySide6`, `cv2` ou `deepface`:** instale novamente as dependências dentro do `.venv` e execute com `./.venv/bin/python app.py`.

**`mpv` não encontrado:** no Arch, `sudo pacman -S mpv`; no Ubuntu, `sudo apt install mpv`.

**Câmera não abre:** feche aplicativos que estejam usando a câmera, confira `/dev/video0`, permissões e `CAMERA_INDEX` em `reconhecimento_facial/configuracoes.py`.

**Modelo YuNet não baixa:** confira a conexão com a internet e tente iniciar novamente. O arquivo ficará em `modelos/`.
