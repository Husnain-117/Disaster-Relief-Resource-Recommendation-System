@echo off
echo ========================================
echo  Compiling LaTeX Report to PDF
echo ========================================
echo.

REM Check if pdflatex is installed
where pdflatex >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: pdflatex not found!
    echo.
    echo Please install MiKTeX or TeX Live:
    echo - MiKTeX: https://miktex.org/download
    echo - TeX Live: https://www.tug.org/texlive/
    echo.
    pause
    exit /b 1
)

echo Compiling FINAL_REPORT.tex...
echo.

REM Compile twice for proper references
pdflatex -interaction=nonstopmode FINAL_REPORT.tex
pdflatex -interaction=nonstopmode FINAL_REPORT.tex

echo.
if exist FINAL_REPORT.pdf (
    echo ========================================
    echo  SUCCESS! PDF Generated
    echo ========================================
    echo.
    echo File: FINAL_REPORT.pdf
    echo.
    echo Opening PDF...
    start FINAL_REPORT.pdf
) else (
    echo ========================================
    echo  ERROR: PDF generation failed
    echo ========================================
    echo Check FINAL_REPORT.log for errors
)

REM Clean up auxiliary files
del FINAL_REPORT.aux FINAL_REPORT.log FINAL_REPORT.out FINAL_REPORT.toc 2>nul

pause
