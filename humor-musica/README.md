# Humor-Musica

Aplicativo de webcam que reconhece uma pessoa cadastrada, estima emoções do rosto reconhecido e escolhe músicas de acordo com a emoção. A interface é feita com PySide6; a detecção facial usa YuNet e a identificação usa embeddings ArcFace.

Este README é o tutorial principal do projeto. Os comandos devem ser executados na pasta do projeto, a mesma que contém `app.py` e `requirements.txt`.

## 1. Requisitos

- Python 3.11 de 64 bits é a opção recomendada. Python 3.10 ou 3.12 também pode funcionar, dependendo das versões disponíveis das dependências.
- Uma webcam funcional.
- Conexão com a internet na primeira execução para baixar o modelo YuNet e os pesos ArcFace usados pelo DeepFace.
- `mpv` instalado e acessível pelo terminal; o aplicativo usa esse programa para reproduzir áudio.
- Uma pasta de músicas organizada por emoção, conforme a seção 5.

## 2. Instalação no Windows

### 2.1 Instalar Python

1. Baixe e instale Python 3.11 de 64 bits em [python.org/downloads](https://www.python.org/downloads/).
2. No instalador, marque **Add python.exe to PATH**.
3. Abra o PowerShell e confirme a instalação:

```powershell
py -3.11 --version
```

### 2.2 Instalar mpv

1. Abra a página de instalação do [mpv para Windows](https://mpv.io/installation/) e baixe uma compilação para Windows.
2. Extraia o pacote para uma pasta permanente, por exemplo `C:\mpv`, e localize a pasta que contém `mpv.exe`.
3. No menu Iniciar, procure **Editar as variáveis de ambiente da sua conta** e abra essa opção.
4. Em **Variáveis de usuário**, selecione `Path`, clique em **Editar** e depois em **Novo**. Adicione o caminho da pasta que contém `mpv.exe` e confirme todas as janelas.
5. Feche e reabra o PowerShell e confirme que o executável está disponível:

```powershell
mpv --version
```

### 2.3 Criar o ambiente e instalar as dependências

No PowerShell, navegue até a pasta do projeto e execute:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Se o projeto estiver em uma pasta sincronizada ou em um caminho com espaços, os comandos continuam válidos quando executados a partir da pasta do projeto.

## 3. Instalação no Arch Linux

Atualize o sistema e instale Python, mpv e bibliotecas usadas pela interface Qt:

```bash
sudo pacman -Syu
sudo pacman -S --needed python python-pip mpv libglvnd libxkbcommon-x11 xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil xorg-xwayland
```

Na pasta do projeto, crie o ambiente virtual e instale as dependências Python:

```bash
python -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

Confira os executáveis:

```bash
mpv --version
./.venv/bin/python --version
```

Se o usuário não tiver acesso à câmera, adicione-o ao grupo `video` e encerre a sessão para aplicar a alteração:

```bash
sudo usermod -aG video "$USER"
```

## 4. Instalação no Ubuntu

Instale Python, mpv e bibliotecas de sistema necessárias ao Qt:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip mpv libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-xinerama0 libxcb-xkb1 libxkbcommon-x11-0
```

Na pasta do projeto, crie o ambiente virtual e instale as dependências Python:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

Confira os executáveis:

```bash
mpv --version
./.venv/bin/python --version
```

## 5. Preparar as músicas

Coloque os arquivos de áudio dentro da pasta `MUSICAS/`, usando uma subpasta para cada emoção. Formatos aceitos: MP3, OGG, WAV, FLAC, M4A, OPUS e AAC.

```text
MUSICAS/
├── feliz/
├── medo/
├── neutro/
├── nojo/
├── raiva/
├── surpresa/
└── triste/
```

Cada pasta pode conter uma ou mais faixas. Quando houver mais de uma, o programa escolhe uma delas aleatoriamente. O `mpv` precisa estar no `PATH` antes de iniciar o aplicativo.

As faixas são arquivos locais e não são distribuídas neste repositório. Inclua somente músicas que você tenha autorização para redistribuir. Fotografias, embeddings e cadastros biométricos também são locais e nunca devem ser publicados.

## 6. Executar o aplicativo

No Windows, a partir do PowerShell na pasta do projeto:

```powershell
.\.venv\Scripts\python.exe app.py
```

No Arch Linux ou Ubuntu:

```bash
./.venv/bin/python app.py
```

Na primeira execução, aguarde o download dos modelos. Esses arquivos são necessários para detecção facial e identificação e podem levar alguns minutos para baixar.

## 7. Fazer o primeiro cadastro

1. Na aba **Configurações**, informe um nome local e escolha de 5 a 50 fotografias por pose.
2. Selecione **Cadastrar / substituir pessoa** e confirme que a pessoa autorizou o cadastro e o armazenamento local dos dados biométricos.
3. Durante a captura, mantenha somente uma pessoa visível e siga as instruções na tela: frontal, esquerda, direita e para cima.
4. Mantenha iluminação adequada e evite movimentos bruscos. O programa só aceita imagens com pose e nitidez suficientes.
5. Ao terminar, o perfil fica salvo em `dados_faciais/perfis/`. Use **Gerenciar perfis** para selecionar ou remover perfis.
6. Inicie o reconhecimento na aba da câmera. A análise emocional e a reprodução musical são realizadas somente para a identidade cadastrada reconhecida.
7. Ao fim de uma faixa, o aplicativo calcula a média das emoções amostradas e só inicia outra música depois de confirmar novamente a presença da pessoa cadastrada.

O botão **Parar música** interrompe a reprodução. Fechar a janela encerra a câmera e a música.

## 8. Estrutura dos dados

```text
dados_faciais/
├── perfil_ativo.json
└── perfis/
	└── NOME_DO_PERFIL/
		├── cadastro.json
		├── embeddings.npz
		└── fotos/
			├── cima/
			├── direita/
			├── esquerda/
			└── frontal/
```

As fotografias e embeddings são dados biométricos sensíveis. Cadastre somente com consentimento explícito e remova perfis quando não forem mais necessários. Em sistemas POSIX, o aplicativo restringe `dados_faciais/` ao usuário atual; no Windows, o acesso segue as permissões da pasta e da conta. O armazenamento local não substitui uma avaliação de conformidade com a LGPD.

## 9. Documentação do código e testes

As funções e métodos do aplicativo, dos módulos de reconhecimento facial e dos testes possuem docstrings em português. Os módulos principais são:

- `app.py`: interface, cadastro, processamento da câmera e fluxo de reconhecimento/música.
- `reconhecimento_facial/face_engine.py`: YuNet, pose, embeddings ArcFace e análise emocional.
- `reconhecimento_facial/armazenamento.py`: criação, leitura, seleção e remoção de perfis.
- `reconhecimento_facial/cadastro.py`: validação de pose e qualidade das imagens.
- `reconhecimento_facial/musica.py`: seleção de faixas, reprodução e média de emoções.
- `emoção.py`: implementação legada de análise emocional por webcam.
- `tests/`: testes de armazenamento, identificação e reprodução musical.

Para executar os testes, use a partir da pasta do projeto:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

No Arch Linux e Ubuntu:

```bash
./.venv/bin/python -m unittest discover -s tests -v
```

## 10. Solução de problemas

- **`No module named PySide6`, `cv2`, `deepface` ou `numpy`:** instale as dependências com o Python do ambiente virtual e execute o aplicativo com esse mesmo executável.
- **`mpv` não encontrado:** confirme `mpv --version` no mesmo terminal. No Windows, confira se a pasta de `mpv.exe` está no `PATH`; no Arch use `sudo pacman -S mpv`; no Ubuntu use `sudo apt install mpv`.
- **A janela Qt não inicia no Linux ou informa falha de plugin:** confira se as bibliotecas do sistema listadas nas instruções da sua distribuição foram instaladas. Em sessão Wayland, tente iniciar com `QT_QPA_PLATFORM=xcb ./.venv/bin/python app.py`.
- **A câmera não abre:** feche outros programas que a estejam usando; no Linux, confira as permissões e, se necessário, o grupo `video`. O índice da câmera pode ser ajustado em `reconhecimento_facial/configuracoes.py` (`CAMERA_INDEX`).
- **O modelo YuNet ou ArcFace não baixa:** confira a conexão com a internet e tente novamente. O YuNet é armazenado em `modelos/`; os pesos do DeepFace ficam no diretório de cache do usuário.
- **Não há música para uma emoção:** confira se a pasta em `MUSICAS/` tem o nome correspondente e contém pelo menos um arquivo de áudio aceito.

## 11. Limitações

- O limiar de distância cosseno padrão é `0.50`; ele pode exigir ajuste conforme câmera, iluminação e pessoa. Um limiar menor tende a reduzir falsas aceitações e pode aumentar rejeições.
- A estimativa de pose é aproximada e pode variar conforme a câmera. Os sinais e limiares estão em `reconhecimento_facial/cadastro.py`.
- A análise emocional é uma estimativa automatizada, não uma avaliação clínica ou uma medição objetiva do estado psicológico.
- O reconhecimento pode falhar com pouca luz, oclusões ou ângulos extremos. Em caso de dúvida, o aplicativo não deve analisar emoções de rostos não correspondentes.
- Este projeto é um protótipo. Para aplicações de maior rigor, considere testes de vivacidade, calibração do limiar com amostras negativas e confirmação de identidade em múltiplos quadros.
