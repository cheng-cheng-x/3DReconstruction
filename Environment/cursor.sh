WINUSER=$(cmd.exe /c echo %USERNAME% 2>/dev/null | tr -d '\r')
CURSOR_BIN=$(find "/mnt/c/Users/$WINUSER/AppData/Local/Programs" -type d -path '*/resources/app/bin' 2>/dev/null | grep -i cursor | head -n 1)

echo "$WINUSER"
echo "$CURSOR_BIN"

export PATH="$PATH:$CURSOR_BIN"
cursor .