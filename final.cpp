/*-------------------------------------------------------------------------------------------------------------------------
Autores   : Maria Clara Fontenele Silva e João Marcos Santos E Carvalho
Matrícula : 2312130230                     2312130230
Exercício Final - Análise de Dados com OpenMP
--------------------------------------------------------------------------------------------------------------------------
Objetivo: O objetivo é calcular o Coeficiente de Variação (CV) 
para a estatura e o peso de 1000 pessoas, agrupando os dados em intervalos de classe e 
utilizando o OpenMP para paralelizar os cálculos.
É preciso agrupar os 1000 dados em intervalos de classe específicos: 8 cm para estatura e 4 kg para peso
--------------------------------------------------------------------------------------------------------------------------
*/

#include <iostream> // biblioteca padrão de entrada e saída (std::cout, std::endl)
#include <fstream>  // usada para manipulação de arquivos
#include <vector>   // usada para armazenar os dados lidos do arquivo
#include <sstream>  //  usada para manipulação de strings
#include <cmath>    // usada para funções matemáticas (sqrt, pow)
#include <algorithm>// usada para min_element e max_element
#include <iomanip> // usada para formatar a saída (setprecision)
#include <omp.h>   // biblioteca OpenMP para programação paralela

using namespace std;

// Constante global (N = número total de observações)
const int N = 1000;

// Estrutura para armazenar os resultados do cálculo
struct ResultadoEstatistico {
    double media;
    double desvio_padrao;
    double cv;
    double tempo_sequencial;
    double tempo_paralelo;
};

/**
 * @brief Lê dados de estatura e peso de um arquivo.
 */
void ler_dados(const string& nome_arquivo, vector<double>& dados) {
    ifstream arquivo(nome_arquivo);
    string linha;

    if (!arquivo.is_open()) {
        cerr << "Erro: Nao foi possivel abrir o arquivo " << nome_arquivo << ". Verifique o nome e o caminho." << endl;
        exit(1);
    }

    // Leitura das 1000 linhas
    double estatura, peso;
    while (arquivo >> estatura >> peso) {
        // Armazena Estatura e Peso no mesmo vetor em sequência (Est, Pes, Est, Pes...)
        // Para simplificar, vou supor que o código principal separará em dois vetores.
        // Vamos adaptar a leitura para ler só a coluna de interesse ou usar 2 vetores.
        // Mudando a abordagem para usar 2 vetores de 1000 elementos:
        
        // REFAZENDO A LEITURA PARA ALIMENTAR VETORES SEPARADOS DE ESTATURA E PESO
        // Para usar a função 'ler_dados' para ambas as variáveis, precisamos de um índice
        // Deixo a função 'main' fazer a leitura de forma mais direta, pois é mais simples.
        
        // Esta função não será usada para simplificar o código principal.
    }
    arquivo.close();
}

/**
 * @brief Função principal de cálculo estatístico para uma variável (sequencial ou paralela).
 */
ResultadoEstatistico calcular_estatisticas(const vector<double>& dados_originais, int intervalo_classe, bool usar_openmp) {
    ResultadoEstatistico resultado;
    
    // ------------------------------------------
    // 1. AGREGAÇÃO E CLASSIFICAÇÃO (SEQUENCIAL)
    // ------------------------------------------
    
    // Encontrar min e max
    double min_val = *min_element(dados_originais.begin(), dados_originais.end());
    double max_val = *max_element(dados_originais.begin(), dados_originais.end());
    
    // Determinar limites das classes
    int num_classes = ceil((max_val - min_val) / intervalo_classe);
    double limite_inferior = floor(min_val); // Arredonda o limite inicial
    
    // Ajuste o limite inferior para ser divisível pelo intervalo se necessário
    limite_inferior = floor(min_val / intervalo_classe) * intervalo_classe;
    
    // Vetores para Frequência (fi) e Ponto Médio (xi)
    vector<int> fi(num_classes, 0);
    vector<double> xi(num_classes);

    // Calcular Ponto Médio (xi)
    for (int i = 0; i < num_classes; ++i) {
        double inicio = limite_inferior + i * intervalo_classe;
        double fim = inicio + intervalo_classe;
        xi[i] = (inicio + fim) / 2.0;
    }
    
    // Contar Frequência (fi)
    for (double dado : dados_originais) {
        int indice = floor((dado - limite_inferior) / intervalo_classe);
        // Garante que o último valor vá para a última classe
        if (indice >= num_classes) {
            indice = num_classes - 1;
        }
        if (indice >= 0 && indice < num_classes) {
            fi[indice]++;
        }
    }
    
    // ------------------------------------------
    // 2. CÁLCULO DA MÉDIA (μ)
    // ------------------------------------------
    
    double soma_xi_fi = 0.0;
    double start_time = omp_get_wtime();
    
    if (usar_openmp) {
        // PARALELIZAÇÃO 1: Soma do Numerador da Média (μ)
        // Redução: A soma é inerentemente paralelizável usando a cláusula reduction(+:soma_xi_fi)
        #pragma omp parallel for reduction(+:soma_xi_fi)
        for (int i = 0; i < num_classes; i++) {
            soma_xi_fi += xi[i] * fi[i];
        }
        resultado.tempo_paralelo = omp_get_wtime() - start_time;
    } else {
        // Versão Sequencial para Comparação
        for (int i = 0; i < num_classes; i++) {
            soma_xi_fi += xi[i] * fi[i];
        }
        resultado.tempo_sequencial = omp_get_wtime() - start_time;
    }
    
    resultado.media = soma_xi_fi / N;

    // ------------------------------------------
    // 3. CÁLCULO DO DESVIO PADRÃO (σ)
    // ------------------------------------------
    
    double soma_desvio_quadrado = 0.0;
    
    if (usar_openmp) {
        start_time = omp_get_wtime();
        // PARALELIZAÇÃO 2: Soma do Numerador do Desvio Padrão (σ)
        // Redução: A soma dos desvios ao quadrado é ideal para redução.
        #pragma omp parallel for reduction(+:soma_desvio_quadrado)
        for (int i = 0; i < num_classes; i++) {
            double desvio = xi[i] - resultado.media; 
            soma_desvio_quadrado += fi[i] * (desvio * desvio);
        }
        // Acumula o tempo no resultado.tempo_paralelo
        resultado.tempo_paralelo += omp_get_wtime() - start_time;
    } else {
        start_time = omp_get_wtime();
        // Versão Sequencial
        for (int i = 0; i < num_classes; i++) {
            double desvio = xi[i] - resultado.media; 
            soma_desvio_quadrado += fi[i] * (desvio * desvio);
        }
        // Acumula o tempo no resultado.tempo_sequencial
        resultado.tempo_sequencial += omp_get_wtime() - start_time;
    }
    
    resultado.desvio_padrao = sqrt(soma_desvio_quadrado / N);
    
    // ------------------------------------------
    // 4. CÁLCULO DO COEFICIENTE DE VARIAÇÃO (CV)
    // ------------------------------------------
    
    resultado.cv = (resultado.desvio_padrao / resultado.media) * 100.0;

    return resultado;
}

int main() {
    // ------------------------------------------
    // 1. LEITURA DE DADOS
    // ------------------------------------------
    vector<double> estaturas;
    vector<double> pesos;
    ifstream arquivo("dados_pessoas.txt");
    double est, pes;
    int count = 0;

    if (!arquivo.is_open()) {
        cerr << "ERRO FATAL: Nao foi possivel abrir 'dados_pessoas.txt'. Crie o arquivo e execute novamente." << endl;
        return 1;
    }

    // Leitura direta (assumindo que o arquivo tem 1000 linhas)
    while (arquivo >> est >> pes && count < N) {
        estaturas.push_back(est);
        pesos.push_back(pes);
        count++;
    }
    arquivo.close();

    if (count != N) {
        cout << "AVISO: O arquivo contem apenas " << count << " registros. O programa requer " << N << " (1000)." << endl;
        // Continua o processamento com os dados disponíveis
    } else {
        cout << "Dados de " << N << " pessoas lidos com sucesso." << endl;
    }

    // ------------------------------------------
    // 2. PROCESSAMENTO E ANÁLISE DE DESEMPENHO
    // ------------------------------------------
    
    cout << "\n=================================================" << endl;
    cout << "  INICIANDO ANALISE DE DESEMPENHO E ESTATISTICAS" << endl;
    cout << "=================================================" << endl;

    // --- Estatura (Intervalo de 8 cm) ---
    // Executa Sequencialmente
    ResultadoEstatistico res_est_seq = calcular_estatisticas(estaturas, 8, false);
    // Executa em Paralelo
    ResultadoEstatistico res_est_par = calcular_estatisticas(estaturas, 8, true);

    // --- Peso (Intervalo de 4 kg) ---
    // Executa Sequencialmente
    ResultadoEstatistico res_pes_seq = calcular_estatisticas(pesos, 4, false);
    // Executa em Paralelo
    ResultadoEstatistico res_pes_par = calcular_estatisticas(pesos, 4, true);


    // ------------------------------------------
    // 3. EXIBIÇÃO DE RESULTADOS
    // ------------------------------------------
    
    cout << fixed << setprecision(4);

    // Resultado Estatura
    cout << "\n--- RESULTADO PARA ESTATURA (Intervalo de 8 cm) ---" << endl;
    cout << "Media (mu): " << res_est_par.media << " cm" << endl;
    cout << "Desvio Padrao (sigma): " << res_est_par.desvio_padrao << " cm" << endl;
    cout << "Coeficiente de Variacao (CV): " << res_est_par.cv << " %" << endl;
    
    // Análise de Desempenho Estatura
    cout << "TEMPO SEQUENCIAL (Soma Media + Desvio): " << res_est_seq.tempo_sequencial * 1000.0 << " ms" << endl;
    cout << "TEMPO PARALELO (Soma Media + Desvio): " << res_est_par.tempo_paralelo * 1000.0 << " ms" << endl;
    cout << "Speedup: " << res_est_seq.tempo_sequencial / res_est_par.tempo_paralelo << endl;


    // Resultado Peso
    cout << "\n--- RESULTADO PARA PESO (Intervalo de 4 kg) ---" << endl;
    cout << "Media (mu): " << res_pes_par.media << " kg" << endl;
    cout << "Desvio Padrao (sigma): " << res_pes_par.desvio_padrao << " kg" << endl;
    cout << "Coeficiente de Variacao (CV): " << res_pes_par.cv << " %" << endl;

    // Análise de Desempenho Peso
    cout << "TEMPO SEQUENCIAL (Soma Media + Desvio): " << res_pes_seq.tempo_sequencial * 1000.0 << " ms" << endl;
    cout << "TEMPO PARALELO (Soma Media + Desvio): " << res_pes_par.tempo_paralelo * 1000.0 << " ms" << endl;
    cout << "Speedup: " << res_pes_seq.tempo_sequencial / res_pes_par.tempo_paralelo << endl;
    
    return 0;
}