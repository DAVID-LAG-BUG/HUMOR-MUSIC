**Humor-Musica: guia de instalacao e uso**

Execute os comandos a partir da pasta do projeto, onde estao `requirements.txt` e `emoção.py`.

Este guia cobre Arch Linux, Ubuntu e Windows 10/11. O `pip` instala somente os pacotes Python de `requirements.txt`; programas do sistema, fontes, permissoes e drivers precisam ser configurados separadamente.

**1. Instalacao**

**1.1. Pre-requisitos do sistema**

Arch Linux:

1. Atualize os repositorios e instale Python, pip, mpv e fontes DejaVu:

```bash
sudo pacman -Syu
sudo pacman -S --needed python python-pip mpv ttf-dejavu
```

2. Se a janela do OpenCV reportar bibliotecas Qt/xcb ausentes, instale:

```bash
sudo pacman -S --needed libglvnd libxkbcommon-x11 xcb-util-cursor xorg-xwayland
```

3. Se a camera nao puder ser aberta, confirme que `/dev/video0` existe. Se o dispositivo exigir permissao do grupo `video`, execute:

```bash
sudo usermod -aG video "$USER"
```

Encerre a sessao e entre novamente para aplicar a alteracao de grupo.

Ubuntu:

1. Atualize os pacotes e instale Python, pip, mpv, fontes e bibliotecas graficas:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip mpv fonts-dejavu-core libgl1 libglib2.0-0 libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0
```

2. Se a camera nao puder ser aberta, confirme `/dev/video0` e as permissoes. Se necessario, adicione seu usuario ao grupo `video`:

```bash
sudo usermod -aG video "$USER"
```

Encerre a sessao e entre novamente para aplicar a alteracao.

Windows 10/11:

1. Instale Python 3.12 ou mais recente em [python.org](https://www.python.org/downloads/windows/). Durante a instalacao, habilite o Python Launcher e a opcao para adicionar Python ao `PATH`.
2. Baixe e extraia uma compilacao do mpv para Windows em [mpv-winbuild-cmake](https://github.com/shinchiro/mpv-winbuild-cmake/releases).
3. Adicione ao `PATH` do usuario a pasta que contem `mpv.exe` e abra um terminal novo. Para conferir, execute `where.exe mpv`.
4. Em Configuracoes > Privacidade e seguranca > Camera, permita o acesso a camera para aplicativos da area de trabalho.
5. Fontes Qt adicionais normalmente nao sao necessarias no Windows.

**1.2. Criar o ambiente virtual**

O ambiente virtual separa as dependencias deste projeto das bibliotecas do sistema. Execute o bloco correspondente ao seu sistema, na pasta do projeto.

Arch Linux ou Ubuntu (bash):

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
```

Windows (PowerShell):

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**1.3. Remover versoes antigas e conflitantes do OpenCV**

Este projeto precisa da dependencia OpenCV headless solicitada pelo DeepFace e da variante com GUI usada para exibir a camera. Ambas sao limitadas a versoes anteriores a 5. Ao atualizar um ambiente virtual existente, remova as variantes anteriores para evitar que arquivos diferentes sobrescrevam o modulo `cv2`. Em um `.venv` novo, pule este passo.

Arch Linux ou Ubuntu:

```bash
./.venv/bin/python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
```

Se o pip informar que algum pacote nao esta instalado, prossiga normalmente.

**1.4. Instalar os pacotes Python**

Arch Linux ou Ubuntu:

```bash
./.venv/bin/python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**1.5. Instalar fontes para os avisos do Qt**

Este passo trata avisos `QFontDatabase` no Linux. As fontes nao sao instaladas pelo pip.

Arch Linux:

```bash
sudo pacman -S ttf-dejavu
```

Ubuntu:

```bash
sudo apt install fonts-dejavu-core
```

Windows usa as fontes do sistema e normalmente nao exige instalacao adicional.

**2. Como usar**

**2.1. Preparar as pastas de musica**

O programa procura a pasta `Músicas/Emocoes` dentro da pasta pessoal do usuario. Crie uma subpasta para cada emocao, usando exatamente estes nomes:

```text
feliz
triste
raiva
medo
nojo
surpresa
neutro
```

Exemplos de caminho:

```text
Linux:   ~/Músicas/Emocoes/feliz
Windows: %USERPROFILE%\Músicas\Emocoes\feliz
```

Coloque os arquivos de audio na pasta da emocao correspondente. Extensoes aceitas: `.mp3`, `.ogg`, `.wav`, `.flac`, `.m4a`, `.opus` e `.aac`. A camera ainda pode funcionar sem musicas, mas nao havera faixa para uma emocao cuja pasta esteja ausente ou vazia.

**2.2. Iniciar e encerrar o programa**

Feche outros aplicativos que possam estar usando a camera e execute o comando do seu sistema.

Arch Linux ou Ubuntu:

```bash
./.venv/bin/python "emoção.py"
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe "emoção.py"
```

A janela da camera abre em tela cheia. Pressione `Q` para encerrar. Na primeira analise, o DeepFace pode baixar arquivos do modelo; mantenha a conexao com a internet e aguarde o download.

Para verificar as dependencias sem abrir a camera:

```bash
./.venv/bin/python -m pip check
```

No Windows, use:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Para confirmar que o mpv esta no `PATH`, execute `mpv --version`; no Windows tambem pode usar `where.exe mpv`.

**3. Possiveis erros e solucoes**

`ModuleNotFoundError: No module named 'deepface'` ou `No module named 'cv2'`:

O programa pode ter sido iniciado com o Python global em vez do Python do `.venv`. Use os comandos da secao 2.2. Se o erro continuar, repita a instalacao da secao 1.4.

`opencv detector requires cv2.CascadeClassifier` ou OpenCV 5.x:

O detector do DeepFace precisa de uma API disponivel no OpenCV 4.x. Confira a versao e a presenca do classificador.

Linux:

```bash
./.venv/bin/python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'CascadeClassifier'))"
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -c "import cv2; print(cv2.__version__, hasattr(cv2, 'CascadeClassifier'))"
```

A versao deve ser menor que 5 e o segundo valor deve ser `True`. Caso contrario, repita a limpeza da secao 1.3 e a instalacao da secao 1.4.

Aviso `QFontDatabase: Cannot find font directory` repetido no Linux:

Instale as fontes DejaVu conforme a secao 1.5. Em geral e um aviso e nao impede a analise, mas as fontes do sistema podem elimina-lo.

Erro de Qt/xcb, como `Could not load the Qt platform plugin xcb`:

No Ubuntu, confira `libgl1`, `libglib2.0-0`, `libxcb-xinerama0`, `libxcb-cursor0` e `libxkbcommon-x11-0`. No Arch Linux, confira `libglvnd`, `libxkbcommon-x11`, `xcb-util-cursor` e `xorg-xwayland`. Feche e reabra o terminal depois de instalar dependencias do sistema.

`Nao foi possivel abrir a camera` ou imagem preta:

Feche videochamadas e navegadores que possam estar usando a camera. Confirme as permissoes do sistema. No Linux, verifique `/dev/video0`; no Windows, permita acesso a camera para aplicativos da area de trabalho. O codigo usa `CAMERA = 0`; se houver varias cameras, altere esse indice em `emoção.py` e tente outro, como `1`.

`O programa mpv nao foi encontrado` ou nenhuma musica toca:

O mpv e um programa do sistema, nao um pacote pip. Instale-o conforme a secao 1.1, abra um terminal novo e confira com `mpv --version`. No Windows, confira se `mpv.exe` esta no `PATH` do usuario.

Mensagem de pasta sem musica ou nenhum arquivo de audio compativel:

Confira o caminho da secao 2.1, os nomes das pastas e as extensoes aceitas. A pasta deve se chamar exatamente `Emocoes`; os nomes das emocoes devem estar em portugues e sem acentos, por exemplo `feliz` e `surpresa`.

Falha ao baixar ou carregar o modelo DeepFace:

Verifique a conexao com a internet e tente novamente. O primeiro uso baixa modelos para o cache do usuario; confirme tambem se ha espaco livre em disco.

**4. Componentes instalados ao seguir o passo a passo**

Pacotes Python instalados pelo pip, listados em `requirements.txt`:

- `deepface`: analise facial e classificacao de emocoes.
- `opencv-contrib-python-headless`: dependencia de OpenCV solicitada pelo DeepFace.
- `opencv-contrib-python`: variante com GUI para camera, janela e exibicao.
- `numpy` e outras dependencias transitivas: instaladas automaticamente pelos pacotes acima.

Componentes instalados pelo gerenciador do sistema:

- `mpv`: reproducao de audio.
- Fontes DejaVu: evitam avisos de fonte do Qt no Linux.
- Bibliotecas Qt/xcb/GL: suporte a janela do OpenCV no Linux.
- Python, pip e venv: interpretador e criacao do ambiente virtual.

Requisitos de hardware e sistema:

- Camera conectada, acessivel e com permissao de uso.
- Conexao com a internet no primeiro carregamento do modelo DeepFace.