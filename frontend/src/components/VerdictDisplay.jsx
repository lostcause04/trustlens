import React from 'react';
import { motion } from 'framer-motion';

const VerdictDisplay = ({ verdict }) => {
  const getVerdictColor = (label) => {
    switch (label.toLowerCase()) {
      case 'true':
      case 'genuine':
      case 'real':
        return 'bg-green-100 text-green-800 border-green-200';
      case 'misleading':
      case 'suspicious':
        return 'bg-yellow-100 text-yellow-800 border-yellow-200';
      case 'fake':
      case 'deceptive':
      case 'fraudulent':
      case 'spam':
        return 'bg-red-100 text-red-800 border-red-200';
      default:
        return 'bg-gray-100 text-gray-800 border-gray-200';
    }
  };

  const getVerdictIcon = (label) => {
    switch (label.toLowerCase()) {
      case 'true':
      case 'genuine':
      case 'real':
        return (
          <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
          </svg>
        );
      case 'misleading':
      case 'suspicious':
        return (
          <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L3.732 16.5c-.77.833.192 2.5 1.732 2.5z" />
          </svg>
        );
      case 'fake':
      case 'deceptive':
      case 'fraudulent':
      case 'spam':
        return (
          <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
          </svg>
        );
      default:
        return null;
    }
  };

  const confidencePercentage = Math.round(verdict.confidence * 100);

  return (
    <motion.div
      className="bg-gray-50 rounded-lg p-6 border border-gray-200"
      initial={{ opacity: 0, scale: 0.95 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.5 }}
    >
      <h3 className="text-lg font-semibold text-gray-900 mb-4">Analysis Results</h3>
      
      {/* Verdict Badge */}
      <div className="flex items-center justify-between mb-4">
        <div className={`flex items-center space-x-2 px-4 py-2 rounded-lg border ${getVerdictColor(verdict.label)}`}>
          {getVerdictIcon(verdict.label)}
          <span className="font-medium">Verdict: {verdict.label}</span>
        </div>
        
        {/* Confidence Score */}
        <div className="text-right">
          <div className="text-2xl font-bold text-gray-900">{confidencePercentage}%</div>
          <div className="text-sm text-gray-600">Confidence</div>
        </div>
      </div>

      {/* Confidence Bar */}
      <div className="mb-6">
        <div className="flex justify-between text-sm text-gray-600 mb-1">
          <span>Confidence Level</span>
          <span>{confidencePercentage}%</span>
        </div>
        <div className="w-full bg-gray-200 rounded-full h-2">
          <motion.div
            className={`h-2 rounded-full ${
              confidencePercentage >= 80 ? 'bg-green-500' :
              confidencePercentage >= 60 ? 'bg-yellow-500' : 'bg-red-500'
            }`}
            initial={{ width: 0 }}
            animate={{ width: `${confidencePercentage}%` }}
            transition={{ duration: 1, delay: 0.3 }}
          />
        </div>
      </div>

      {/* Explanation */}
      <div>
        <h4 className="font-medium text-gray-900 mb-2">Analysis Explanation:</h4>
        <ul className="space-y-2">
          {verdict.explanation.map((item, index) => (
            <motion.li
              key={index}
              className="flex items-start space-x-2 text-gray-700"
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.3, delay: 0.5 + index * 0.1 }}
            >
              <div className="w-2 h-2 bg-blue-500 rounded-full mt-2 flex-shrink-0"></div>
              <span>{item}</span>
            </motion.li>
          ))}
        </ul>
      </div>

      {/* Timestamp */}
      <div className="mt-4 pt-4 border-t border-gray-200">
        <p className="text-sm text-gray-500">
          Analysis completed at {new Date(verdict.timestamp).toLocaleString()}
        </p>
      </div>
    </motion.div>
  );
};

export default VerdictDisplay;
