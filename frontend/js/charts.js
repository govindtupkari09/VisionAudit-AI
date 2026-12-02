Chart.defaults.color = '#8492a8';
Chart.defaults.font.family = 'Inter';

const trainingCanvas = document.getElementById('trainingChart');

new Chart(trainingCanvas, {
    type: 'line',

    data: {
        labels: ['1', '2', '3', '4', '5', '6', '7', '8'],

        datasets: [{
            label: 'Training Loss (Illustrative)',
            data: [1.8, 1.4, 1.2, 0.95, 0.8, 0.65, 0.52, 0.4],

            borderColor: '#4285ff',
            backgroundColor: '#4285ff20',
            fill: true,
            tension: 0.4
        }]
    },

    options: {
        responsive: true,
        maintainAspectRatio: false,

        plugins: {
            legend: {
                display: false
            }
        },

        scales: {
            x: {
                title: {
                    display: true,
                    text: 'Epoch'
                },
                grid: {
                    color: '#202d40'
                }
            },

            y: {
                grid: {
                    color: '#202d40'
                }
            }
        }
    }
});

new Chart(document.getElementById('datasetChart'), {

    type: 'doughnut',

    data: {
        labels: ['Resistors', 'Capacitors', 'ICs', 'Connectors'],

        datasets: [{
            data: [30, 25, 25, 20],

            backgroundColor: [
                '#4285ff',
                '#9670ff',
                '#21c58e',
                '#f5a742'
            ],

            borderWidth: 0
        }]
    },

    options: {
        responsive: true,
        maintainAspectRatio: false,

        plugins: {
            legend: {
                position: 'bottom'
            }
        }
    }
});